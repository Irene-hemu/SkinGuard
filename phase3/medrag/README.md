# Phase 3 医学证据检索

SkinGuard 从 NCBI Bookshelf StatPearls 官方存档读取原始章节，以官方目录中的稳定章节链接核对来源。当前 corpus 标识为 `MedRAG_derm_subset`。实际收录范围、排除规则、版本、大小和构建耗时在 [manifest.json](manifest.json)。StatPearls 由 StatPearls Publishing LLC 出版，原始章节在本地以 CC BY-NC-ND 4.0 条件用于非商业研究，审阅包仅包含来源与检索指标等可共享信息。[NCBI LitArch 下载说明](https://www.ncbi.nlm.nih.gov/sites/books/about/ftp/) [StatPearls 来源和许可](https://www.ncbi.nlm.nih.gov/sites/books/NBK430685/?report=reader)

检索适配参考固定版本的 MedRAG StatPearls 章节和段落组织，用 SQLite FTS5 的 BM25 排序。程序从已下载的 NCBI XML 归档流式读取、按皮肤科主题和临床观察章节入索引。它在数据库内记录作者、章名、节名与章节 URL，禁止未定位或无相应许可的章节进入索引。单一来源最多一条片段，返还最多五条供本地审阅，记录去重后最多八条候选的来源标识。涉及皮肤镜、显微镜、活检等专用检查的片段做词法排除或标为一般资料，临床照片是否真正适用仍需人工判断。检索得分是排序分，文献只提供一般知识。[MedRAG 固定版本](https://github.com/gzxiong/MedRAG/tree/7599a728a28789fd601728c08d313b1148051f41) [StatPearls 数据说明](https://huggingface.co/datasets/MedRAG/statpearls)

## 复现

在项目根目录运行。下载可通过用户提供的公开依赖代理，运行时检索不需要网络。下面的初次下载使用 `.partial` 暂存，连接中断后将第一个 `curl` 增加 `-C -` 续传。只有完整文件才改名。对能力有限或无外网的节点，可以在授权环境内提供与归档清单校验一致的文件。

```bash
mkdir -p .runtime/phase3/medrag
curl -fsS --max-time 1200 -x http://127.0.0.1:27898 \
  https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz \
  -o .runtime/phase3/medrag/statpearls.tar.gz.partial
mv .runtime/phase3/medrag/statpearls.tar.gz{.partial,}
curl -fsSL --max-time 60 -x http://127.0.0.1:27898 \
  'https://www.ncbi.nlm.nih.gov/sites/books/NBK430685/toc/?report=reader' \
  -o .runtime/phase3/medrag/chapters.html
.runtime/clean-cpu-venv/bin/python scripts/phase3_medrag.py build
.runtime/clean-cpu-venv/bin/python scripts/phase3_medrag.py query irregular_border
.runtime/clean-cpu-venv/bin/python scripts/phase3_medrag.py benchmark
.runtime/clean-cpu-venv/bin/python -m pytest -q tests/test_phase3_medrag.py
```

下载源会更新。核对归档和目录的 SHA-256，必要时在 `build` 命令后加 `--expected-archive-sha256` 和 `--expected-toc-sha256` 参数。当前构建以临时 SQLite 文件完成后原子替换，未完成的临时文件无法被运行时读取。离线命令输出短片段，仅供授权的本地审阅。外发报告使用不含片段的 `development_benchmark.json`。

## 开发验收口径

[问题表](development_questions.json) 预先指定 20 个正向问题及候选章节名、5 个资料不足或跨领域问题和 5 个模态不匹配问题。[开发测评](development_benchmark.json) 的正向判据仅检查前五条标题是否包含锚点。该数字适合发现检索主题跑偏，章名命中仍可能返回不适用段落。两个独立组员的原文相关性和适用性评审尚未录入。否定判据主要测枚举与模态防线，体现边界控制，无法估计自由文本临床问题下的语义拒绝率。

官方目录中章节 ID 对齐的命中记为来源可定位。脚本另支持显式公开章节抽验 `benchmark --verify-public-links 10 --public-proxy http://127.0.0.1:27898`，检查线上 NCBI 章节 ID、精确标题和本地节锚点。抽验只请求由官方目录给出的通用文献 URL。后续人工验收应按题标注相关性和临床照片适用性，记录各自结果及分歧。两位组员的记录齐备后才能判定 P3-2 的人工门槛。
