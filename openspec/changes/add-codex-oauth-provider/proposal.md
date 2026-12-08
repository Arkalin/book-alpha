# Proposal

## Why

BookAlpha 的在线研究角色目前只能用 API Key 调用模型。为本机 CLI 增加一个显式选项，让操作者用自己的 Codex 授权运行这些角色，同时保留现有 API Key 和离线工作流。

## What Changes

- 用可选的实验配置选择 Codex OAuth；默认继续用 OpenAI 兼容 API。Codex 未授权或调用失败时不得回退到 API Key。
- 为操作者提供首次登录、查看本地授权状态、取消登录及退出重登路径。由官方 Codex 客户端办理授权和续期；BookAlpha 不读取、保存或转发其令牌。
- 通过受限的本地 Codex 客户端执行模型响应。书籍检索仍只由 BookAlpha 已注册的有界检索工具执行；因子代码仍只走原有因子沙箱，封存 Test 数据不进入此路径。
- 不把 ChatGPT 当作 BookAlpha 的网站登录。共享的 Web 演示不消费本机 Codex 会话；独立的离线语料导入、嵌入、重排和 PDF 解析保持其现有配置。

## Capabilities

### New Capabilities

无。

### Modified Capabilities

- `agent-runtime`：按选定的认证方式建立角色客户端，并规定本机 Codex OAuth 的交互和执行边界。
- `experiment-config`：记录显式选择的传输及角色模型，保留历史配置和不含凭据的快照。

## Impact

涉及实验配置加载、在线角色模型客户端、进化 CLI 和 Web 在线演示的可用性边界。仅启用 Codex 时要求有受支持版本的官方独立 CLI；不会增加 Python 运行依赖或改动默认端点、现有鉴权、数据加载和沙箱。
