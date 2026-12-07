# BookAlpha Dashboard / 看板

M5 将使用 Vite、React、TypeScript、ECharts、React Flow 和 KaTeX 搭建看板，提供四个视图。

- **Overview** 展示实验概况与回测结果。
- **Evolution Explorer** 浏览因子进化树和节点详情。
- **Decay Diagnosis** 查看六维衰减诊断及相关指标。
- **Live Demo** 通过 SSE 展示实时进化，实时服务不可用时可离线回放 `events.jsonl`。

`package.json` 和 `node_modules/` 均留待 M5 初始化。届时可在 `frontend/` 运行以下命令。

```sh
npm install
npm run dev
```
