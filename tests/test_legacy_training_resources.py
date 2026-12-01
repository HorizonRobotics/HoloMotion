from holomotion.src.training.spare_resources import legacy_accounting


def test_legacy_controller_mounts(tmp_path):
    cpu = tmp_path / "cpu,cpuacct" / "worker"
    cpu.mkdir(parents=True)
    for name, text in {"cpu.cfs_quota_us":"400000","cpu.cfs_period_us":"100000","cpu.stat":"nr_throttled 2","cpuacct.usage":"2000000000"}.items():
        (cpu / name).write_text(text)
    memory = tmp_path / "memory"
    memory.mkdir()
    for name, value in {"memory.limit_in_bytes":4096,"memory.usage_in_bytes":1024,"memory.failcnt":2}.items():
        (memory / name).write_text(str(value))
    values = legacy_accounting(tmp_path,"3:cpu,cpuacct:/worker\n2:memory:/worker")
    assert values == {"cpu.max":"400000 100000","cpu.stat":"usage_usec 2000000\nnr_throttled 2",
                      "memory.max":"4096","memory.current":"1024","memory.events":"failcnt 2"}
