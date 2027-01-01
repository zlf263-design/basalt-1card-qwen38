# 隐私脱敏说明

本仓库所有日志、报告与补丁在上传前已做脱敏：

- 主机名 / IP / 内网网段 → `<GPU-HOST>`、`<GPU-HOST-LAN>`、`<VPN-SUBNET>` 等占位符
- 用户名 `/home/zlf263/` → `/home/user/`
- SSH 密码等凭据 → `<REDACTED>`（原始交接文档里的密码引用一并脱敏）

日志均为 benchmark 原始输出，只包含引擎加载/测速信息，不含提示词内容或个人数据。
