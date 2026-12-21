# Đồ thị Tri thức Chính trị gia Việt Nam (1975–2026)

Hệ thống xây dựng **Đồ thị tri thức (Knowledge Graph)**, **Phân tích mạng xã hội (SNA)**, **Mô hình hóa quyền lực theo thời gian & Mô phỏng rút nút (1975–2026)** và **Web App trực quan hóa tích hợp Chatbot lai 3 tầng (UI Glossary + SLM 7-Tool Router + Agentic GraphRAG)** trên dữ liệu chính trị gia Việt Nam.

> **Quy mô đồ thị cuối cùng:** **`8.661` nút** • **`76.196` cạnh** • **`20` loại quan hệ** • **Small-World $\sigma = 43.37$** ($\gamma = 57.59$, $\lambda = 1.3278$) • **SLM cục bộ:** `qwen3.5-custom:latest` (4,2B qua Ollama).

---

## 1. Kiến trúc tổng thể (6 lớp)

1. **Thu thập gốc (`src/crawler_snowball.py`):**
   - Khởi phát từ **`28` trang hạt giống** trên Wikipedia tiếng Việt (lãnh đạo chủ chốt giai đoạn 1975–nay), mở rộng theo chiến lược **Snowball BFS** (độ sâu `0–4`).
   - Duyệt **`17.919`** trang, tự lọc **`9.087`** trang lệch chủ đề và **`1.608`** trang định hướng → giữ lại **`3.015`** bài viết hợp lệ thuần BFS (`fallback_refill_count = 0`).
2. **Làm giàu dữ liệu (2 nguồn bổ sung):**
   - Kho dữ liệu tham chiếu [mad-uet/mxhCrawl](https://github.com/mad-uet/mxhCrawl) (bổ sung `78` chính khách Việt Nam, `321` cạnh `HELD_POSITION`, `1.526` cạnh `BELONGS_TO_ORG`, `740` cạnh kế nhiệm và các cạnh thủ tục/tổ chức).
   - Cổng Thông tin điện tử Chính phủ (`chinhphu.vn`): cập nhật cơ cấu nhân sự năm 2026 và bổ sung `49` cạnh biến động cơ quan (`MERGED_INTO`: 38, `SPLIT_INTO`: 11).
3. **Tiền xử lý Infobox/NLP & Chuẩn hóa SLM (`src/infobox_parser.py`, `src/nlp_extractor.py`, `src/llm_normalizer.py`):**
   - Khôi phục đa nhiệm kỳ lồng nhau (`embed = yes`), tách chức danh ghép/bí danh, trích xuất `birth_year`/`death_year`, chuỗi tiền nhiệm–kế nhiệm, trưởng thành từ cơ sở và luân chuyển cán bộ.
   - Chuẩn hóa biến thể chức danh bằng **Local SLM `qwen3.5-custom:latest`** (4,2B qua Ollama) kèm Guardrail chống sai lệch: từ **`5.379`** chức danh thô → **`4.669`** chức danh chuẩn (giảm **`710`** biến thể trùng lặp, chặn **`9`** ánh xạ sai, **`0`** lỗi API).
4. **Lưu trữ kép (`Neo4j DBMS` + `NetworkX RAM`):**
   - **Neo4j** lưu trữ bền vững và hỗ trợ truy vấn Cypher (`import_to_neo4j.py`).
   - **NetworkX** trong RAM tăng tốc tính toán SNA, đường đi Multi-hop và chụp nhanh đồ thị theo từng năm (`1975–2026`).
5. **Động cơ phân tích (`src/graph_analyzer.py`, `src/graph_engine.py`):**
   - **SNA tĩnh:** Degree, PageRank, Betweenness, Small-World ($\sigma = 43.37$), 8 cộng đồng **Clauset–Newman–Moore** và dòng chảy luân chuyển cán bộ.
   - **Cỗ máy Thời gian & Mô phỏng Rút nút (1975–2026):** Thang phân cấp **`T1–T6`**, công thức quyền lực bão hòa $P(u,t) = B + D + U$ (hàm $\tanh$, ngưỡng gắn kết $A(u,v) \ge 0.45$), phát hiện đảo hạng (`T4` vượt `T5`), so sánh chuyển giao 2 mốc năm và đo tác động rút nút (`Liên thông`, `LCC`, `L`, `ΔL`).
    - **Chatbot lai 3 tầng (kèm `system` policy kiểm soát năng lực/giới hạn):**
      - *Tầng 0:* 6 lệnh nhanh (`/focus`, `/path`, `/compare`, `/timeline`, `/diff`, `/global`) & **UI Glossary** (hiểu cả text copy nhiều dòng từ giao diện).
      - *Tầng 1:* **SLM 7-Tool Router** (chọn JSON có cấu trúc, gọi nối tiếp tối đa 2 bước): `get_power_ranking`, `get_person_power`, `compare_years`, `simulate_removal`, `compare_group`, `find_path`, `portrait_and_relations`.
      - *Tầng 2:* **Agentic GraphRAG Global + Neo4j Cypher** (giải đại từ nhiều lượt, sinh đồ thị con bằng chứng).
      - Hỗ trợ render **bảng Markdown (GFM)** trực tiếp trong giao diện chat và chặn bịa đặt/dự đoán ngoài dữ liệu đồ thị.
6. **Web App tương tác (`app.py`, `templates/index.html`, `templates/passport.html` — Flask + Cytoscape.js):**
   - **6 chế độ khám phá** trong menu `[≡]`: *Toàn cảnh*, *Focus (1–2 hop)*, *Liên kết & So sánh (N người)*, *Thời gian & Rút nút (1975–2026)*, *Kiểm thử Độ bền Mạng*, và *Suy luận GraphRAG*.
   - **Hồ sơ Sự nghiệp Chính trị (`/passport/<pol_id>`):** Dòng thời gian căn hàng tự động & cuộn ngang mượt khi phát, đồng bộ Sáng/Tối với app chính.
   - Quy ước thị giác thống nhất (**Màu = Cụm cộng đồng C1–C8**, **Kích cỡ = Độ quan trọng / Quyền lực**), 4 bố cục (*Gom cụm*, *Đồng tâm*, *Giãn thưa*, *Vòng tròn*), **Dark/Light mode**, thanh công cụ tự căn giữa màn hình (tránh chồng lấn bảng thông tin), hướng dẫn **Spotlight `[?]`** (SVG `<mask>`) và giới hạn màn hình tối thiểu **`≥ 1280×720px`**.

---

## 2. Thống kê Đồ thị Tri thức & Phân tích Mạng xã hội

| Loại nút | Số lượng | Quan hệ chính | Số lượng |
| :--- | :---: | :--- | :---: |
| `Politician` | **3.097** | `CO_LEADER` | **41.414** |
| `Position` | **4.765** | `HELD_POSITION` | **11.037** |
| `Organization` | **726** | `BELONGS_TO_ORG` | **7.128** |
| `Location` | **68** | `PREDECESSOR_OF` / `SUCCESSOR_OF` | **5.679 / 5.679** |
| `Term` | **5** | `NATIVE_OF` / `TRANSFERRED_TO` | **2.037 / 1.008** |
| **Tổng nút** | **8.661** | **Tổng cạnh (20 loại)** | **76.196** |

- **Các quan hệ khác:** `ROSE_FROM_GRASSROOTS` (678), `DELEGATE_OF` (556), `CENTRAL_COMMITTEE_MEMBER` (466), `DEPUTY_OF` (307), `PROMOTED_TO_CENTRAL` (113), `MERGED_INTO` (38), `SUCCEEDS_ORGANIZATION` (13), `SPLIT_INTO` (11), `DISMISSED` (9), `ELECTED` / `APPOINTED` / `CONFIRMED` (7 / 7 / 7), `SUBORDINATE_TO` (2).
- **Chứng minh Thế giới nhỏ (trên LCC gồm `2.465` chính khách, `21.768` cạnh):**
  - $L = 3.9709$ (ER $L_{\text{rand}} = 2.9905$) → $\lambda = 1.3278$
  - $C = 0.4246$ (ER $C_{\text{rand}} = 0.0074$) → $\gamma = 57.59$
  - $\sigma = \gamma / \lambda = \mathbf{43.37 \gg 1}$
- **Luân chuyển cán bộ:** `678` lượt trưởng thành từ cơ sở • `113` lượt thăng tiến lên TW • `1.008` lượt luân chuyển (`742` TW→ĐP, `155` ĐP ngang, `65` ĐP→TW, `46` TW ngang).
- **8 cộng đồng CNM:** C1 (749), C2 (524), C3 (330), C4 (311), C5 (177), C6 (96), C7 (45), C8 (43).

---

## 3. Cấu trúc mã nguồn

```text
social-network-graph/
├── app.py                     # Flask backend & REST API (Graph, Timeline, Removal, Group, GraphRAG)
├── import_to_neo4j.py         # Nạp dữ liệu từ CSV vào Neo4j qua Bolt driver
├── run_pipeline.py            # Script điều phối pipeline thu thập, chuẩn hóa & phân tích
├── requirements.txt           # Thư viện Python cần thiết
├── src/
│   ├── config.py              # Cấu hình đường dẫn & từ điển tỉnh/cơ quan TW/loại quan hệ
│   ├── crawler_snowball.py    # Bộ thu thập Snowball BFS từ Wikipedia tiếng Việt
│   ├── infobox_parser.py      # Làm sạch Wikitext & bóc tách Infobox đa nhiệm kỳ (kèm death_year)
│   ├── nlp_extractor.py       # Khai phá luân chuyển / cơ sở / đoàn ĐBQH từ văn bản tiểu sử
│   ├── llm_normalizer.py      # Chuẩn hóa chức danh bằng Ollama (qwen3.5-custom:latest) + Guardrail
│   ├── graph_builder.py       # Dựng đồ thị nền & chiếu mạng lưới chính khách
│   ├── llm_graph_builder.py   # Dựng đồ thị tích hợp chuẩn hóa SLM & chống trùng cạnh
│   ├── neo4j_loader.py        # Xuất Cypher, GraphML, CSV, Web JSON
│   ├── graph_analyzer.py      # Tính chỉ số SNA, Small-World, cộng đồng CNM & sinh biểu đồ
│   ├── career_passport.py     # Trích xuất Hồ sơ Sự nghiệp Chính trị & chứng cứ nguồn
│   └── graph_engine.py        # Engine thời gian thực: SNA, Timeline/Removal, Stress Lab, Policy Guardrail & 7-Tool Router
├── templates/
│   ├── index.html             # Web App Cytoscape.js (6 chế độ, bảng Markdown, Dark/Light, Spotlight [?], ≥ 1280×720px)
│   └── passport.html          # Trang Hồ sơ Sự nghiệp Chính trị (đồng bộ Light/Dark, dòng thời gian tự cuộn)
├── tests/
│   └── test_passport_and_stress.py  # Kiểm thử Career Passport & Network Stress Lab
└── data/                      # Dữ liệu raw, processed & export (nodes.csv, edges.csv, network_stats.json...)
```

---

## 4. Hướng dẫn cài đặt & chạy nhanh

```powershell
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. (Tùy chọn) Chạy lại toàn bộ pipeline thu thập & chuẩn hóa
python run_pipeline.py

# 3. Nạp dữ liệu vào Neo4j (Bolt mặc định: bolt://localhost:7687)
python import_to_neo4j.py <mat_khau_neo4j>

# 4. Khởi động Web App (cần Ollama đang bật với model qwen3.5-custom:latest cho Chatbot)
python app.py
# Mở trình duyệt tại: http://127.0.0.1:5000
```

---

## 5. Nguồn dữ liệu & Tham chiếu
- Dữ liệu chính: **Wikipedia tiếng Việt** (CC BY-SA 4.0)
- Nguồn làm giàu bổ sung: [mad-uet/mxhCrawl](https://github.com/mad-uet/mxhCrawl) và **Cổng Thông tin điện tử Chính phủ** (`chinhphu.vn`)

---

## 6. Tính năng Web App & Danh sách API

> **Địa chỉ mặc định:** `http://127.0.0.1:5000` (yêu cầu độ phân giải tối thiểu **`≥ 1280×720px`**).

### 6.1. Bảng tổng hợp tính năng & API tương ứng

| Tính năng / Chế độ | Mô tả chính | Route / API |
| :--- | :--- | :--- |
| **Giao diện chính** | Canvas Cytoscape.js, 4 bố cục (*Gom cụm*, *Đồng tâm*, *Giãn thưa*, *Vòng tròn*), Dark/Light mode, hướng dẫn **Spotlight `[?]`** | `GET /` |
| **Thống kê tổng quan** | Số nút, số cạnh, mật độ, chỉ số Small-World và phân bố cụm cộng đồng | `GET /api/overview` |
| **1. Đồ thị Toàn cảnh** | Khám phá toàn mạng hoặc lớp *Xương sống* (54 hạt nhân), lọc theo cụm `C1–C8` / Ngoài cụm | `GET /api/global_graph` |
| **Tìm kiếm thông minh** | Hỗ trợ tiếng Việt không dấu; 2 chế độ *Toàn cục* và *Đồ thị này* (tự căn giữa nút đang vẽ) | `GET /api/search?q=<tên>` |
| **2. Focus (1–2 hop)** | Xem mạng lưới lân cận của một chính khách, bật/tắt *Nối chéo*, lọc theo loại quan hệ | `GET /api/portrait/<pol_id>` |
| **3. Liên kết & So sánh (N người)** | So sánh chỉ số SNA, ma trận khoảng cách, điểm chung và nút cầu nối; tìm đường đi Multi-hop không giới hạn (cảnh báo `!` khi > 5) | `GET/POST /api/analyze_group`<br>`GET /api/compare`<br>`GET /api/multihop` |
| **4. Thời gian & Rút nút (1975–2026)** | Mô hình quyền lực bão hòa $B+D+U$, lọc bậc `T1–T6`, Top 10 & Đảo hạng, so sánh 2 mốc năm, đo mức gắn kết $A(u,v)$ và mô phỏng rút nút | `GET /api/timeline_tiers`<br>`GET /api/timeline`<br>`GET /api/timeline_compare`<br>`GET /api/timeline_affinity` |
| **5. Kiểm thử Độ bền Mạng** | Mô phỏng loại bỏ nút trên đồ thị chiếu chính khách với 4 chiến lược (*Một nút đang chọn*, *Một nhóm nút* có autocomplete, *Ngẫu nhiên theo tỷ lệ* + `seed`, *Top Cầu nối Betweenness*); layout `preset` + gom cụm vẽ mượt, hiển thị 3 thẻ (*Trước & Sau khi rút*, *So sánh chiến lược*, *Cầu nối mới*) | `GET/POST /api/simulate_removal` |
| **6. Suy luận GraphRAG & Chatbot lai 3 tầng** | Giao diện chat bên trái hỗ trợ render **bảng Markdown (GFM)**, 6 lệnh nhanh (`/focus`, `/path`, `/compare`, `/timeline`, `/diff`, `/global`), **UI Glossary**, **SLM 7-Tool Router** và **Neo4j Cypher**, kèm **`system` policy** chặn bịa số liệu / dự đoán ngoài dữ liệu đồ thị | `POST /api/graphrag/query`<br>`POST /api/graphrag/portrait`<br>`POST /api/graphrag/multihop` |
| **Hồ sơ Sự nghiệp Chính trị** | Trang hồ sơ độc lập (mở từ nút **Hồ sơ** trong khung **THÔNG TIN NODE**), tự đồng bộ **Sáng / Tối**, gồm *Dấu vân tay Mạng lưới*, *Hành trình Sự nghiệp* (dòng thời gian căn bằng mép trên & tự cuộn ngang mượt), *Quá trình Chức vụ*, *Lịch sử Cơ quan*, *Hành trình Địa lý*, *Cột mốc Sự nghiệp*, *Nhân vật Liên quan* (2 bước) và chứng cứ nguồn gốc (không dùng LLM tạo mốc mới) | `GET /passport/<pol_id>`<br>`GET /api/passport/<pol_id>?hops=2&max_related=50` |

### 6.2. Ví dụ payload cho `POST /api/simulate_removal`

```json
{
  "strategies": [
    {"type": "selected", "ids": ["pol-1"]},
    {"type": "random", "percentage": 10, "seed": 42},
    {"type": "betweenness", "top_k": 3}
  ]
}
```

Response trả về một baseline và các scenario độc lập gồm: danh sách node bị rút, chỉ số trước/sau (`LCC`, số thành phần liên thông, độ dài đường đi TB), số cạnh mất, thay đổi Betweenness, danh sách cầu nối mới và đồ thị con để trực quan hóa. Các tham số cũ (`ids`, `top_k`, `metric`) vẫn được hỗ trợ tương thích.

### 6.3. Kiểm thử tự động

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```
