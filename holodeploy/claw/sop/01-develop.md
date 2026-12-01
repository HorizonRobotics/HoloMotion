# 开发与文档维护 SOP

[English](01-develop.en.md) | 简体中文

## 开始

1. 阅读 [AGENTS.md](../../AGENTS.md) 和 [架构入口](../architecture/README.md)。
2. 查看 `git status --short`、当前分支及 diff，保护已有修改。
3. 用 `rg` 定位相关配置、接口、源码与测试，先读直接相关的 RFC / Lesson。
4. 确定目标、验收条件与改动范围；跨模块或协议设计先记录 RFC。

## 实现与验证

- 新部署能力放在 Rust；保留 controller、HAL、runtime 的职责边界。
- 契约、配置布局变化同步更新版本、codec、调用方及必要的回归测试。
- 按改动选择检查；先读测试是否会访问硬件。常见静态 / 单元检查入口如下：

```bash
git diff --check
.venv/bin/ruff check python
.venv/bin/python -m pytest -q python/tests
# 在 rust/ 下选择受影响 crate；例：
cargo test -p hd-core
```

- 按需使用 [Rust 构建说明](../../docs/rust.md) 与 Makefile 的检查入口，
  不为纯文档变更构建整套部署环境。缺依赖、模型或设备时明确记录跳过与原因。
- 涉及真实动作的命令必须取得紧邻执行前的明确确认；确认只覆盖用户批准的范围。
  不通过调宽安全阈值或关闭检查来使验证通过。

### 本体部署测试范围

- 保留本体启动授权、时钟与容器身份、Guard/控制权交接、遥操作、状态录制和离线 NPZ 播放测试。
- 相机预览/标定、灵巧手、MCAP collector 和旧 Thor 部署/回放入口已经退出本体部署范围；
  不再通过直接调用旧内部函数或伪造外设服务来测试它们成功启动。
- 旧入口保留拒绝启动及迁移提示的回归测试；`status` / `stop` 用替身验证分发，不操作真实进程。
- 协议兼容字段、XR 手柄输入和现存参考回放不能仅因包含 `hand` / `collection` / `replay` 字样而删除测试。

## 交付

更新相关架构 / RFC / SOP / Lesson 和任务状态，避免复制已有设计正文。
汇报变更、实际执行的检查、结果和验证边界。
提交、推送、打 tag 依 AGENTS.md 需要明确授权；已有用户授权在其范围内有效。
