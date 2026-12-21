"""tests/test_social_v2.py Verification suite for the production-grade SocialManager. Mocks TwitterAPI.io v2
endpoints and verifies session recovery + media flow.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from titan_hcl.expressive.social import SocialManager

@pytest.fixture
def mock_metabolism():
    return AsyncMock()

@pytest.fixture
def mock_memory():
    m = AsyncMock()
    m.fetch_social_metrics.return_value = {
        "daily_likes": 0, "daily_replies": 0,
        "mentions_received": 0, "reply_likes": 0,
    }
    m.add_social_history = MagicMock()
    return m

@pytest.mark.asyncio
async def test_smart_login_success(mock_metabolism, mock_memory):
    """Verify that _get_smart_session handles the 2026-era login_cookies key."""
    manager = SocialManager(mock_metabolism, memory=mock_memory)
    manager.config = {
        "user_name": "test",
        "email": "test@example.com",
        "password": "pass",
        "totp_secret": "SECRET",
        "webshare_static_url": "proxy_url"
    }
    
    # Mock successful login response
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "status": "success",
        "login_cookies": "MOCK_SESSION_123"
    }
    
    with patch.object(manager.client, "post", return_value=mock_response):
        with patch.object(manager, "_update_config_session") as mock_update:
            session = await manager._get_smart_session()
            assert session == "MOCK_SESSION_123"
            mock_update.assert_called_once_with("MOCK_SESSION_123")

@pytest.mark.asyncio
async def test_reactive_session_recovery(mock_metabolism, mock_memory, tmp_path):
    """Verify Option B: Retry on Expired session — and that the new session is PERSISTED, to the config file this
    manager was given.
    """
    manager = SocialManager(mock_metabolism, memory=mock_memory)
    manager.config = {"auth_session": "EXPIRED_SESSION"}
    config_file = tmp_path / "config.toml"
    config_file.write_text('[twitter_social]\nauth_session = "EXPIRED_SESSION"\n')
    manager._config_path = str(config_file)
    
    # First response: Expired
    resp1 = MagicMock()
    resp1.json.return_value = {"status": "error", "msg": "Session expired"}
    
    # Second response: Success (after login)
    resp2 = MagicMock()
    resp2.json.return_value = {"status": "success"}
    
    # Mock login
    login_resp = MagicMock()
    login_resp.json.return_value = {"status": "success", "login_cookies": "NEW_SESSION"}
    
    with patch.object(manager.client, "post", side_effect=[resp1, login_resp, resp2]):
        success = await manager.create_tweet("Testing recovery")
        assert success is True
        assert manager.config["auth_session"] == "NEW_SESSION"
        assert config_file.read_text() == '[twitter_social]\nauth_session = "NEW_SESSION"\n'

def test_the_old_engagement_poll_has_no_caller_in_the_product():
    """The test that stood here drove that method through mocks and looked for a log line it no longer prints — a
    test of code the product does not run. The daily reply/like limits it was about are enforced by the X gateway
    and tested there (`tests/test_social_x_gateway.py`). What is worth holding is the decision: nothing calls the
    old poll.
    """
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "titan_hcl"
    callers = [f"{path.relative_to(root)}:{n}"
               for path in sorted(root.rglob("*.py"))
               for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
               if re.search(r"\.monitor_and_engage\(", line) and not line.lstrip().startswith("#")]
    assert callers == []
    assert sum(1 for _ in root.rglob("*.py")) > 300          # the scan looked at the product, not at nothing


if __name__ == "__main__":
    pytest.main([__file__])
