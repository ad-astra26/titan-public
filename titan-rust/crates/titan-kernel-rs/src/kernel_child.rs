//! kernel_child — a child process, watched by its pid.

use std::io;
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::process::ExitStatusExt;
use std::process::ExitStatus;

use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;
use tokio::io::unix::AsyncFd;
use tokio::io::Interest;

/// A child of this process. Dropping it neither ends nor collects the child.
#[derive(Debug)]
pub struct KernelChild {
    pid: i32,
    ended: AsyncFd<OwnedFd>,
}

impl KernelChild {
    /// Watch `pid`, a child of this process that nobody has collected yet; anything else is an error. Needs a tokio
    /// runtime.
    pub fn watch(pid: u32) -> io::Result<Self> {
        let pid = pid as i32;
        // SAFETY: a plain system call; it returns a new descriptor or -1.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the descriptor is new and nobody else owns it.
        let fd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
        // A pid from another program's list may be gone, or a stranger's by now.
        // SAFETY: `info` is a plain struct that outlives the call; WNOWAIT leaves the status there.
        let ours = unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if ours != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            pid,
            ended: AsyncFd::with_interest(fd, Interest::READABLE)?,
        })
    }

    /// The process number.
    pub fn id(&self) -> u32 {
        self.pid as u32
    }

    /// Resolves once the child has ended. Its exit status stays with Linux.
    pub async fn ended(&self) {
        // The pidfd is readable from the end on. An error here means the runtime is stopping.
        let _ = self.ended.readable().await;
    }

    /// Take the exit status of a child that has ended.
    pub fn collect(&self) -> io::Result<ExitStatus> {
        let mut status = 0;
        // SAFETY: `status` outlives the call. WNOHANG: never blocks the runtime.
        match unsafe { libc::waitpid(self.pid, &mut status, libc::WNOHANG) } {
            0 => Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "the child is still running",
            )),
            n if n == self.pid => Ok(ExitStatus::from_raw(status)),
            _ => Err(io::Error::last_os_error()),
        }
    }

    /// Wait for the end and take the exit status.
    pub async fn wait(&self) -> io::Result<ExitStatus> {
        self.ended().await;
        self.collect()
    }

    /// End it now (SIGKILL).
    pub fn kill(&self) {
        let _ = kill(Pid::from_raw(self.pid), Signal::SIGKILL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[allow(clippy::zombie_processes)] // collected by its number, which is what is tested
    fn sh(script: &str) -> KernelChild {
        let child = Command::new("/bin/sh")
            .args(["-c", script])
            .spawn()
            .unwrap();
        KernelChild::watch(child.id()).unwrap()
    }

    #[tokio::test]
    async fn the_exit_status_is_there_until_someone_collects_it() {
        let first = sh("exit 7");
        first.ended().await;
        // Another watcher, as in a renewed kernel that has only the number.
        let second = KernelChild::watch(first.id()).unwrap();
        assert_eq!(second.wait().await.unwrap().code(), Some(7));
        assert!(second.collect().is_err(), "collected once, then gone");
    }

    #[tokio::test]
    async fn a_running_child_has_no_status_and_a_killed_one_has_no_exit_code() {
        let child = sh("exec sleep 600");
        assert_eq!(
            child.collect().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        child.kill();
        let status = child.wait().await.unwrap();
        assert_eq!((status.code(), status.signal()), (None, Some(9)));
    }
}
