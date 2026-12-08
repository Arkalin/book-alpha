# 导入 EPUB 到双库 RAG

在仓库根目录安装 `python -m pip install -e ".[rag]"`。其中 `lxml` 用于 EPUB 的结构解析；PDF 的 Docling 后端仍需 `.[parse]`，MinerU 仍需对应的本地命令。Markdown 不需要 PDF 后端。

先用单独的目录试导入，保留现有语料和索引。复制 `configs/rag.yaml` 为 `rag-epub.yaml`，仅在副本中把 `rag.libraries` 的四个路径全改成独立目录，例如：

```yaml
  libraries:
    alpha_idea_raw_dir: "/tmp/bookalpha-epub-example/raw/alpha_idea"
    remediation_raw_dir: "/tmp/bookalpha-epub-example/raw/remediation"
    alpha_idea_index_dir: "/tmp/bookalpha-epub-example/index/alpha_idea"
    remediation_index_dir: "/tmp/bookalpha-epub-example/index/remediation"
```

把合法获取的 `.epub` 放入相应原始目录，无须转换。两个库都支持 EPUB、PDF、`.md` 和 `.markdown`。入口会递归发现源文件；每次运行都构建并发布一对索引，不是把单本书追加到现有索引。失败不会切换已发布的版本。

```bash
python scripts/ingest_books.py --config rag-epub.yaml
BOOKALPHA_RAG_CONFIG=rag-epub.yaml python -c '
from bookalpha.rag import search_alpha_ideas, get_chapter_context
for hit in search_alpha_ideas("量价反转"):
    print(hit.citation)
    print(get_chapter_context(hit.chunk_id).center_chunk.text)
'
```

正式建库需要配置标注与嵌入服务，检索需要嵌入与精排服务（`configs/llm.yaml` 或 `BOOKALPHA_LLM_CONFIG`）。解析器自身只读包内静态文本；原文片段会送到**你配置的**标注端点。只用合成语料和替身模型验收可运行 `python -m pytest tests/rag`（需 `.[dev,rag]`），无需密钥或行情。

## 正文范围与引文

- 读取 [EPUB 2](https://idpf.org/epub/20/spec/OPF_2.0_latest.htm) / [EPUB 3](https://www.w3.org/TR/epub/) 的首个书籍版本，按 OPF 主书脊顺序提取 XHTML 段落和标题，忽略非线性附录、导航目录及包内重复出现的同一正文文档。无正文标题时用 EPUB 3 导航或 EPUB 2 NCX 的文档标签，再回退到 XHTML 标题或包内路径。
- EPUB 返回 `page: null`，例：`量化手册, 价格压力, EPUB 量化手册.epub!/EPUB/Text/ch1.xhtml, block 3, char 1`。`epub_location` 提供原始库目录内的相对路径、包内路径、节序号、文本块序号和块内字符偏移。后三项从 1 开始；文本块按该包内文档中保留的正文顺序编号，不计标题和跳过的内容。字符偏移按空白归一化后的 Unicode 字符计，不是字节位置，也不是页码。原文回查仍使用 `chunk_id`，PDF/Markdown 原有引用不变。
- 不加载外部资源，不执行脚本，不把书解压到磁盘，不渲染 CSS、图像或 SVG，也不做 OCR、版式复现或 PDF 式公式还原。仅有图片、受 DRM 保护、损坏或缺少可提取正文的 EPUB 会报错并指明文件。仅做字体混淆的字体可跳过，不读取或还原字体。
- 单书 ZIP 上限 128 MiB、10,000 个 ZIP 成员；单个读取的 XML 文档上限 4 MiB，累计 32 MiB。超限的书请先使用有权处理的文本版本。
