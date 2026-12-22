//! child_starter — the kernel's MAIN thread starts every child, and nothing else can.

use std::future::Future;
use std::marker::PhantomData;
use std::sync::{mpsc, Arc};

use tokio::runtime::Runtime;
use tokio::sync::oneshot;
use tracing::warn;

use crate::kernel_child::KernelChild;
use crate::spawn::{
    spawn_guardian_hcl, spawn_substrate, spawn_titan_hcl, spawn_titan_hcl_api,
    spawn_titan_hcl_api_reload_child, SpawnConfig, SpawnError,
};

/// What Linux gives a main thread, and `#[tokio::main]` gave the kernel. std's default is 2 MiB.
const KERNEL_THREAD_STACK: usize = 8 * 1024 * 1024;

/// Proof of being on the thread that starts children. It cannot leave its thread (not `Send`).
pub struct StarterThread(PhantomData<*const ()>);

impl StarterThread {
    #[cfg(test)]
    pub(crate) fn for_test() -> Self {
        Self(PhantomData)
    }
}

/// Which child to start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChildKind {
    /// `titan-trinity-rs`.
    Substrate,
    /// `scripts/guardian_hcl.py` (L1 supervisor).
    GuardianHcl,
    /// `scripts/titan_hcl.py` (L2 orchestrator).
    TitanHcl,
    /// `scripts/titan_hcl_api.py` (L3): first start and respawn.
    TitanHclApi,
    /// The new API of a zero-downtime reload.
    TitanHclApiReload,
}

impl ChildKind {
    fn spawn(
        self,
        on: &StarterThread,
        cfg: &SpawnConfig,
    ) -> Result<Option<KernelChild>, SpawnError> {
        match self {
            ChildKind::Substrate => spawn_substrate(on, cfg).map(Some),
            ChildKind::GuardianHcl => spawn_guardian_hcl(on, cfg),
            ChildKind::TitanHcl => spawn_titan_hcl(on, cfg),
            ChildKind::TitanHclApi => spawn_titan_hcl_api(on, cfg),
            ChildKind::TitanHclApiReload => spawn_titan_hcl_api_reload_child(on, cfg),
        }
    }
}

type Started = Result<Option<KernelChild>, SpawnError>;

enum Order {
    Start {
        kind: ChildKind,
        config: Arc<SpawnConfig>,
        reply: oneshot::Sender<Started>,
    },
    /// The async kernel has ended; the starter thread is free.
    Finished,
}

/// Sends orders to the starter thread.
#[derive(Clone)]
pub struct ChildStarter(mpsc::Sender<Order>);

impl ChildStarter {
    /// Start a child from the starter thread. `Ok(None)`: this child is switched off.
    pub async fn start(&self, kind: ChildKind, config: &Arc<SpawnConfig>) -> Started {
        let (reply, started) = oneshot::channel();
        let order = Order::Start {
            kind,
            config: Arc::clone(config),
            reply,
        };
        self.0.send(order).map_err(|_| SpawnError::StarterGone)?;
        started.await.map_err(|_| SpawnError::StarterGone)?
    }
}

/// Run `kernel` on a thread of its own, and start its children from the calling thread until it ends. `main`
/// calls this, so the calling thread is the process's main thread.
pub fn run_beside<T, F>(runtime: &Runtime, kernel: impl FnOnce(ChildStarter) -> F + Send) -> T
where
    T: Send,
    F: Future<Output = T>,
{
    /// Frees the starter thread also when the kernel panics.
    struct Finish(mpsc::Sender<Order>);
    impl Drop for Finish {
        fn drop(&mut self) {
            let _ = self.0.send(Order::Finished);
        }
    }

    let (orders_tx, orders) = mpsc::channel();
    std::thread::scope(|scope| {
        let running = std::thread::Builder::new()
            .name("kernel-async".into())
            .stack_size(KERNEL_THREAD_STACK)
            .spawn_scoped(scope, move || {
                let _finish = Finish(orders_tx.clone());
                runtime.block_on(kernel(ChildStarter(orders_tx)))
            })
            .expect("start the kernel's async thread");

        let on = StarterThread(PhantomData);
        let _runtime = runtime.enter(); // tokio watches the child through the runtime's I/O driver
        while let Ok(Order::Start {
            kind,
            config,
            reply,
        }) = orders.recv()
        {
            if let Err(Ok(Some(child))) = reply.send(kind.spawn(&on, &config)) {
                // Whoever ordered it is gone, so nothing would watch or stop this child.
                warn!(
                    ?kind,
                    pid = child.id(),
                    "child started for nobody; ending it"
                );
                child.kill();
            }
        }
        running
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_start_after_the_kernel_has_ended_is_an_error_not_a_hang() {
        let runtime = Runtime::new().unwrap();
        let starter = run_beside(&runtime, |starter| async move { starter });
        let config = Arc::new(crate::spawn::tests::test_config());
        let result = runtime.block_on(starter.start(ChildKind::Substrate, &config));
        assert!(matches!(result, Err(SpawnError::StarterGone)));
    }

    #[test]
    fn a_failed_start_comes_back_to_whoever_ordered_it() {
        let runtime = Runtime::new().unwrap();
        let config = Arc::new(crate::spawn::tests::test_config());
        let result = run_beside(&runtime, |starter| async move {
            starter.start(ChildKind::Substrate, &config).await
        });
        assert!(matches!(result, Err(SpawnError::SpawnFailed { .. })));
    }
}
