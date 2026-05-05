# LAB DAY 19 — GraphRAG với corpus chính sách nội bộ (NetworkX + Matplotlib)

---

## 1. Mã nguồn (Deliverable 1)

### 1.1 Cấu trúc thư mục 

| Thành phần | Mô tả |
|------------|--------|
| `data/docs/*.txt` | Corpus văn bản (HR, IT, Refund, SLA, Access Control). |
| `data/graphrag_benchmark_20_questions.json` | 20 câu benchmark + `gold_answer`, `expected_facts`. |
| `pipeline_run.py` | **Cửa vào thống nhất**: gọi lần lượt index / graph / query / eval (thêm `src` vào `PYTHONPATH`). |
| `src/step1_index_triples.py` | **Bước 1 — Indexing**: LLM `gpt-4o-mini` trích xuất triple → `artifacts/step1_triples.jsonl`. |
| `src/graphrag_step1/` | Module hỗ trợ bước 1: client OpenAI, chunking, schema triple, prompt trích xuất. |
| `src/step2_build_graph_networkx.py` | **Bước 2 — Construction**: đọc JSONL triple → `networkx.MultiDiGraph` → lưu pickle + thống kê. |
| `src/graphrag_step2/nx_builder.py` | Ghép node/edge, dedup entity, metadata `source_file` / `chunk_id` trên cạnh. |
| `src/graphrag_step2/matplotlib_viz.py` | **Trực quan hóa đồ thị bằng Matplotlib** (Deliverable 2). |
| `src/step3_query_graph_networkx.py` | **Bước 3 — Querying**: chọn seed (LLM) + **2-hop** + textualize + trả lời (LLM). |
| `src/graphrag_step3/graph_query.py` | Logic subgraph 2-hop + format ngữ cảnh. |
| `src/step4_eval_compare_flat_vs_graph.py` | **Bước 4 — Evaluation**: Flat RAG (TF‑IDF + top‑k chunk) vs GraphRAG + judge LLM. |
| `src/graphrag_eval/` | Flat index TF‑IDF, trả lời có context, chấm điểm so với benchmark. |
| `artifacts/` | Kết quả sinh ra: triple, graph pickle, PNG, CSV/JSON đánh giá. |

Mock data và corpus tách khỏi code: **`data/`** là dữ liệu; **`src/`** chỉ chứa pipeline.

---

## 2. Ảnh chụp / hình đồ thị tri thức — Matplotlib (Deliverable 2)

Đồ thị được vẽ bằng **Matplotlib + NetworkX**, code tách riêng tại:

- `src/graphrag_step2/matplotlib_viz.py` — hàm `draw_knowledge_graph_matplotlib(...)`.
- CLI: sau bước 1, chạy bước 2 với `--draw` để xuất PNG (mặc định `artifacts/graph_nx.png`).

Ví dụ:

```bash
conda activate py312
python pipeline_run.py graph --draw
```

Hoặc:

```bash
python src/step2_build_graph_networkx.py --draw
```

**File ảnh (Matplotlib PNG):**

![Đồ thị tri thức (Matplotlib)](artifacts/graph_nx.png)

**Thống kê graph (từ `artifacts/graph_nx.stats.json`):**

- Nodes: **188**
- Edges (triples): **143**
- Phân bổ cạnh theo tài liệu:
  - `access_control_sop.txt`: 44
  - `hr_leave_policy.txt`: 28
  - `sla_p1_2026.txt`: 28
  - `it_helpdesk_faq.txt`: 25
  - `policy_refund_v4.txt`: 18

*Nếu hình quá đông nhãn cạnh, có thể giảm số nút hiển thị bằng `--max-draw-nodes 80`.*

---

## 3. Bảng so sánh benchmark 20 câu — Flat RAG vs GraphRAG (Deliverable 3)

### 3.1 Cách sinh bảng đầy đủ 20 câu

Sau khi đã có:

1. **`artifacts/step1_triples.jsonl`** được index **trên toàn bộ** `data/docs/` (đừng dừng ở 1 file), và  
2. **`artifacts/graph_nx.gpickle`** được build lại từ triple đầy đủ (`pipeline_run.py graph --draw`),

chạy đánh giá:

```bash
conda activate py312
python pipeline_run.py eval
```

Kết quả:

| File | Nội dung |
|------|----------|
| `artifacts/step4_eval_results.csv` | Bảng so sánh từng câu: câu hỏi, `gold_answer`, câu trả lời Flat / Graph, `flat_correct`, `graph_correct`, cờ hallucination (`flat_hallucinates`, `graph_hallucinates`), token, thời gian. |
| `artifacts/step4_eval_results.jsonl` | Giống CSV **cộng** `flat_context`, `graph_context`, `judge_verdict` (để phân tích sai lệch). |
| `artifacts/step4_eval_summary.json` | Thống kê tổng hợp; đồng thời cảnh báo **`missing_benchmark_docs_in_graph_edges`** nếu graph chưa bao phủ đủ tài liệu benchmark. |

Câu hỏi “phức tạp hơn” (medium/hard):

```bash
python pipeline_run.py eval --only-hard
```

### 3.2 Ghi nhận trường hợp lab yêu cầu *(Flat hallucinate nhưng Graph đúng)*

Cột **`showcase_flat_halluc_graph_ok`** trong CSV đánh dấu các vàn mà Flat bị hallucination trong khi Graph trả lời **đầy đủ đúng** (theo tiêu chí judge trong code). Lọc trong Excel/Google Sheets hoặc bằng Python.

### 3.3 Tóm tắt ví dụ (chạy thử chỉ `--limit 2`)

Dưới đây là **kết quả thực nghiệm đầy đủ 20 câu** (file bảng chi tiết nằm ở `artifacts/step4_eval_results.csv` và `artifacts/step4_eval_results.jsonl`).

**Tóm tắt từ `artifacts/step4_eval_summary.json`:**

- Số câu benchmark: **20**
- Thời gian chạy Step 4 (tổng): **~149.81s**
- Bao phủ tài liệu trong graph: **đủ 5/5** (`missing_benchmark_docs_in_graph_edges = []`)
- `both_ok`: **4** (cả Flat và Graph đều đúng hoàn toàn theo judge)
- `flat_halluc`: **0**
- `graph_halluc`: **14**
- `showcase_flat_halluc_graph_ok`: **0**

**Lưu ý:** `graph_halluc` cao chủ yếu do GraphRAG hiện tại textualize nhiều cạnh/thuộc tính, khiến LLM đôi khi suy diễn quá mức khi context chưa đủ sát câu hỏi. Phần này có thể cải thiện bằng cách tăng chất lượng seed selection + lọc cạnh theo predicate liên quan + ưu tiên path đúng theo `source_files`.

| ID | Flat (`correct` / `halluc.`*) | Graph (`correct` / `halluc.`*) | Showcase |
|----|-------------------------------|--------------------------------|----------|
| Q01 | 2 / no | 0 / yes | no |
| Q02 | 2 / no | 0 / yes | no |

\* `halluc.` = hallucinates theo judge LLM. Khi rebuild graph và chạy full `eval`, bảng 20 hàng được lấy trực tiếp từ `artifacts/step4_eval_results.csv`.

---

## 4. Phân tích ngắn gọn chi phí — Token & thời gian khi xây đồ thị (Deliverable 4)

Chi phí chính nằm ở **Bước 1**: mỗi chunk gọi `gpt-4o-mini` để sinh triple. Thông tin được ghi vào **`artifacts/step1_triples.summary.json`**.

### 4.1 Số liệu từ lần indexing gần nhất (snapshot trong repo)

| Chỉ số | Giá trị |
|--------|--------|
| Model | `gpt-4o-mini` |
| Số file corpus đã index | 5 |
| Số chunk | 10 |
| Tổng triple | 143 |
| Thời gian | ~58.99 s |
| `prompt_tokens` | 4804 |
| `completion_tokens` | 2745 |
| `total_tokens` | 7549 |

**Nhận xét:** token và thời gian **tăng tuyến tính** theo số chunk (≈ số lần gọi LLM indexing). Sau khi có triple cố định, **Bước 2 (NetworkX + Matplotlib)** không gọi API — chỉ tốn thời gian CPU và ghi file (`graph_nx.gpickle`, `graph_nx.png`).

Đánh giá Bước 4 có thêm token cho: trả lời Flat + trả lời Graph + judge; chi tiết từng câu trong cột usage của CSV/jsonl.

---

