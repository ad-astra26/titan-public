"""Settings the schema declares and `config.toml.example` does not carry — each with the reason."""
SECRET = "a secret: it lives in ~/.titan/secrets.toml"
NOBODY_READS_IT = "nothing reads it; it stays declared while a running Titan's own file may still hold it"
FLEET = "only for several Titans who share one X account"
PROVIDER_DEFAULT = "optional: absent = the provider's own model is used"

NOT_IN_THE_EXAMPLE = {
    "console.telegram_bot_token": SECRET,
    "synthesis.user_id_hash_salt": SECRET,
    "backup.auto_fund_avg_uploads_per_day": NOBODY_READS_IT,       # [backup.fund] replaced these six
    "backup.auto_fund_daily_cap_sol": NOBODY_READS_IT,
    "backup.auto_fund_enabled": NOBODY_READS_IT,
    "backup.auto_fund_meditation_reserve_sol": NOBODY_READS_IT,
    "backup.auto_fund_min_runway_days": NOBODY_READS_IT,
    "backup.auto_fund_target_runway_days": NOBODY_READS_IT,
    "backup.local_diff_enabled": NOBODY_READS_IT,
    "events_teacher.cycle_window_size": NOBODY_READS_IT,
    "events_teacher.land_threshold_events": NOBODY_READS_IT,
    "expressive.ollama_model": NOBODY_READS_IT,
    "inference.ollama_cloud_fast_models": NOBODY_READS_IT,
    "inference.ollama_cloud_heavy_models": NOBODY_READS_IT,
    "inference.ollama_cloud_light_models": NOBODY_READS_IT,
    "microkernel.bus_ipc_socket_enabled": NOBODY_READS_IT,
    "stealth_sage.ollama_host": NOBODY_READS_IT,
    "stealth_sage.ollama_model": NOBODY_READS_IT,
    "synthesis.recall.augment_chat": NOBODY_READS_IT,
    "inference.ollama_cloud_fast_model": "optional: absent = the light model, also when that one runs on your machine",
    "inference.venice_fast_model": PROVIDER_DEFAULT,
    "inference.venice_heavy_model": PROVIDER_DEFAULT,
    "inference.venice_light_model": PROVIDER_DEFAULT,
    "social_x.consumers.delegate_T2": FLEET,
    "social_x.consumers.delegate_T3": FLEET,
    **{f"social_x.limits.{t}.{k}": FLEET for t in ("T1", "T2", "T3")
       for k in ("max_posts_per_hour", "max_replies_per_hour", "min_post_interval")},
    "synthesis.fork_gc_live": "a switch for a trial: absent = only count what would be cleaned, delete nothing",
}
