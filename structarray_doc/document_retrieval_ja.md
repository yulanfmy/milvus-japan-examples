# Milvus 3.0 の StructArray を使ってみよう ― 文書の構造と文脈を活かした検索

前回の[商品画像検索編](https://github.com/yulanfmy/milvus-japan-examples/tree/main/structarray)では、1商品に複数の画像を持たせました。今回は設備の故障修理報告書を題材に、検索の粒度と文脈の保持に注目します。

現場から入力されるのは、まだ原因が分からない段階での症状や写真です。過去の症状・写真に似た箇所を検索し、そこから故障報告書の原因調査、修理内容、測定結果を取得したいとします。

**Query A（症状）**：「冷却水循環ポンプの運転中に振動が徐々に大きくなり、軸受付近から異音が発生している。流量に大きな変化はない。」

**Query B（写真）**：現場で撮影した疑似故障箇所の写真。データベースに登録しない独立の画像を使います。

<img src="samples/query_damage.png" width="150" alt="Query B：検索用画像（AI生成）">

検証するデータモデルは2つです。

- A：1報告書 = 1 Entity。本文チャンクを1つの StructArray に保存する。
- B：1報告書 = 1 Entity。本文・図（写真やグラフ）・表を同じ StructArray に保存し、原文の順序と関連セクションを保持する。

本記事では Zilliz Cloud と PyMilvus 3.0.4 を使用します。Milvus OSS 3.0.7 でも実行できる構成とし、接続コードをコメントアウトして記載しています。サンプル文書・数値・画像はすべて架空またはAI生成です。故障診断や修理手順の正しさを検証するものではありません。まず人工ベクトルで検索の違いを確認し、最後に任意で実際のモデルを試します。サーバー上の動作およびモデル推論は未検証で、期待値は実測ログではありません。

## 0. 実行環境
Notebook と `samples/` を同じディレクトリに置き、上から順に実行します。既に SDK が入っていればインストールは不要です。

```python
%pip install pymilvus==3.0.4
```

```python
import os, json
from pathlib import Path
from uuid import uuid4
from pymilvus import MilvusClient, DataType, AnnSearchRequest, RRFRanker
from pymilvus.client.embedding_list import EmbeddingList
from IPython.display import display, Image

# Zilliz Cloud
client = MilvusClient(
    uri=os.environ["ZILLIZ_URI"],
    token=os.environ["ZILLIZ_TOKEN"],
)

# Milvus OSS 3.0.7（利用する場合は上の接続コードをコメントアウト）
# client = MilvusClient(uri="http://localhost:19530")
suffix = uuid4().hex[:8]
text_collection = "fault_text_" + suffix
context_collection = "fault_context_" + suffix
rows = json.loads(Path("samples/documents.json").read_text(encoding="utf-8"))
print([(r["doc_id"], r["title"]) for r in rows])
```

## 1. サンプルデータと Schema

| ID | 過去の症状 | 報告された原因 | 写真 |
|---|---|---|---|
| 101 | 振動増加・異音・流量変化なし | 軸受摩耗 | <img src="samples/bearing_101.png" width="150" alt="101"> |
| 102 | 振動増加・発熱 | 芯ずれ | <img src="samples/coupling_102.png" width="150" alt="102"> |
| 103 | 振動増加・流量低下 | キャビテーション | <img src="samples/impeller_103.png" width="150" alt="103"> |
| 104 | 異音・温度上昇 | 潤滑不良 | <img src="samples/bearing_104.png" width="150" alt="104"> |

報告書101には振動推移図と修理前後の測定表もあります。

<img src="samples/vibration_trend.png" width="150" alt="振動推移図">

| 測定項目 | 修理前 | 修理後 |
|---|---:|---:|
| 振動速度 RMS (mm/s) | 5.2 | 2.1 |
| 流量 (m³/h) | 30.0 | 30.0 |

通常の Flat Schema は1チャンクを1行とし、`doc_id` を持たせます。StructArray では1報告書を1行にし、各チャンクの属性とベクトルを同じ要素に保存します。Grouping や親IDによる追加取得は Flat Schema でも可能ですが、StructArray では文書単位の EmbeddingList スコアリングも選べます。

```text
Flat Schema                  StructArray
101 / c01 / 振動             101 / P-101 / blocks[
101 / c02 / 異音                 c01 / 振動 / vector,
101 / c03 / 流量                 c02 / 異音 / vector,
101 / c04 / 原因                 c03 / 流量 / vector,
...                              c04 / 原因 / vector, ... ]
```

`block_id` は安定した引用ID、`kind` は text / figure / table、`section` と `page` は関連文脈と原文位置、`asset` は PNG の参照先です。`emb` と `emb_list` は同一のテキストベクトルですが、[現行のIndex仕様](https://milvus.io/docs/index-structarray-fields.md)では2種類の検索モードに別々のサブフィールドが必要です。`image_emb` は独立した画像ベクトル空間です。`has_image` は有効な画像ベクトルの有無を示します。写真以外の要素（本文・表・説明テキストのみのグラフ）には非ゼロのダミーベクトル `[0.0, 0.0, 0.0, 1.0]` を格納し、`has_image=False` とします。画像検索と Hybrid Search の画像リクエストでは必ず `element_filter(blocks, $[has_image] == true)` を指定し、ダミーベクトルを検索対象から除外します。今回の環境では要素単位NULLを利用せず、互換性を優先します。要素単位NULLに対応したSDK・サーバーでは、ダミーベクトルの代わりにNULLを利用できる場合があります。

AとBは同じ Schema を使い、Aには本文だけ、Bには図表も登録します。比較のための2 Collectionであり、本番で両方を持つ必要はありません。

```python
schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
schema.add_field("doc_id", DataType.INT64, is_primary=True)
schema.add_field("title", DataType.VARCHAR, max_length=512)
schema.add_field("equipment", DataType.VARCHAR, max_length=64)
block = client.create_struct_field_schema()
for name in ["block_id", "kind", "section", "asset"]:
    block.add_field(name, DataType.VARCHAR, max_length=256)
block.add_field("page", DataType.INT64)
block.add_field("content", DataType.VARCHAR, max_length=4096)
block.add_field("emb", DataType.FLOAT_VECTOR, dim=4)
block.add_field("emb_list", DataType.FLOAT_VECTOR, dim=4)
block.add_field("image_emb", DataType.FLOAT_VECTOR, dim=4)
block.add_field("has_image", DataType.BOOL)
schema.add_field("blocks", DataType.ARRAY, element_type=DataType.STRUCT,
                 struct_schema=block, max_capacity=32)

index = client.prepare_index_params()
for field, metric in [("emb", "COSINE"), ("emb_list", "MAX_SIM_COSINE"), ("image_emb", "COSINE")]:
    index.add_index(field_name=f"blocks[{field}]", index_type="HNSW",
                    metric_type=metric, params={"M": 16, "efConstruction": 200})
for collection in [text_collection, context_collection]:
    client.create_collection(collection_name=collection, schema=schema, index_params=index)
```

## 2. A：本文チャンクを1報告書にまとめる

図表を除いた本文だけを登録します。報告書101は6チャンクを持つ1行になります。

```python
text_rows = [{**r, "blocks": [b for b in r["blocks"] if b["kind"] == "text"]} for r in rows]
client.insert(collection_name=text_collection, data=text_rows)
client.load_collection(collection_name=text_collection)
client.query(collection_name=text_collection, filter="doc_id == 101",
             output_fields=["title", "blocks[block_id]", "blocks[content]"], consistency_level="Strong")
```

### 2.1 症状から最も近いチャンクを探す

入力の症状は1つの文章ですが、3つの観点に分けられます。今回は振動・異音・流量をそれぞれ独立の人工ベクトルで表現します。`q1` は振動の観点のみを検索する比較用クエリです。文章全体の実Embeddingではありません。4次元の値は検索挙動を説明するための設計値で、実際の意味表現ではありません。

```python
query_text = "冷却水循環ポンプの運転中に振動が徐々に大きくなり、軸受付近から異音が発生している。流量に大きな変化はない。"
query_texts = ["運転中に振動が徐々に大きくなる", "軸受付近から異音が発生する", "流量に大きな変化はない"]
q1 = [1.0, 0.0, 0.0, 0.0]
q2 = [0.0, 1.0, 0.0, 0.0]
q3 = [0.0, 0.0, 1.0, 0.0]
fields = ["title", "blocks[block_id]", "blocks[content]", "blocks[kind]", "blocks[section]"]
cosine = {"metric_type": "COSINE", "params": {"ef": 64}}
maxsim = {"metric_type": "MAX_SIM_COSINE", "params": {"ef": 64}}
client.search(collection_name=text_collection, data=[q1], anns_field="blocks[emb]",
              limit=3, output_fields=fields, search_params=cosine, consistency_level="Strong")
```

期待値：102/c01 = 1.0、101/c01 = 0.8、103/c01 = 0.6。最も似た振動の記述は102です。`doc_id` は親の報告書ID、`offset` は要素の配列位置です。

### 2.2 Grouping：報告書ごとに最良のチャンクを返す

同じ報告書の複数要素が上位に来る場合は、親の主キーでグループ化します。最良チャンクのスコアによる選択であり、複数観点をまとめた文書スコアではありません。

```python
client.search(collection_name=text_collection, data=[q1], anns_field="blocks[emb]",
              group_by_field="doc_id", limit=3, output_fields=fields,
              search_params=cosine, consistency_level="Strong")
```

### 2.3 MaxSim：複数の症状から報告書を評価する

各クエリベクトルについて報告書内の最大類似度を取り、合計します。

| 報告書 | 振動 | 異音 | 流量変化なし | MaxSim |
|---|---:|---:|---:|---:|
| 101 | 0.8 | 0.8 | 0.8 | 2.4 |
| 102 | 1.0 | 0.0 | 0.0 | 1.0 |
| 103 | 0.6 | 0.0 | 0.0 | 0.6 |
| 104 | 0.0 | 0.9 | 0.0 | 0.9 |

振動だけでは102が上位ですが、複数の症状を合わせると101が上位になります。原因や修理結果を入力に含める必要はありません。MaxSimは厳密なANDではなく、同じ要素が複数クエリに寄与することもあります。実Embeddingでは否定表現（流量低下 vs 変化なし）の識別性能にも注意します。

```python
query = EmbeddingList()
query.add(q1)
query.add(q2)
query.add(q3)
doc_hits = client.search(collection_name=text_collection, data=[query], anns_field="blocks[emb_list]",
                         limit=4, output_fields=["title"], search_params=maxsim, consistency_level="Strong")
doc_hits
```

### 2.4 文書を選んでから根拠チャンクを探す

MaxSimは個々の一致要素のoffsetを返さないため、選択した報告書のIDに絞って各症状の根拠を再検索します。期待値は101のc01、c02、c03です。

```python
doc_id = doc_hits[0][0]["doc_id"]
client.search(collection_name=text_collection, data=[q1, q2, q3], anns_field="blocks[emb]",
              filter=f"doc_id == {doc_id}", limit=1, output_fields=fields,
              search_params=cosine, consistency_level="Strong")
```

## 3. B：本文・図・表を同じ StructArray に保存する

```text
報告書101 / blocks（原文順）
  c01  text    p.1  symptom ──┐ 振動
  f01  figure  p.1  symptom   │ 振動推移図
  c02  text    p.1  symptom   │ 異音
  c03  text    p.1  symptom ──┘ 流量
  c04  text    p.2  cause   ──┐ 原因調査
  f02  figure  p.2  cause   ──┘ 損傷写真
  c05  text    p.3  result  ──┐ 修理結果
  t01  table   p.3  result    │ 測定表
  c06  text    p.3  result  ──┘ 測定条件
```

図表も独立した検索要素にします。図や表の説明テキストにはテキストベクトルを付与し、故障写真には画像ベクトルも付与します。本文・表・グラフには有効な画像ベクトルがないため、ダミーベクトルを格納し、has_image=False とします。PNGバイナリはDBに格納せず、参照先を保存します。関連本文の判定は自動ではなく、アプリが `section` などを使います。

```python
client.insert(collection_name=context_collection, data=rows)
client.load_collection(collection_name=context_collection)
client.query(collection_name=context_collection, filter="doc_id == 101",
             output_fields=["blocks[block_id]", "blocks[kind]", "blocks[section]"], consistency_level="Strong")
```

### 3.1 MATCH_ANY と element_filter

同じ振動のクエリで、表を持つ報告書を選ぶ場合と、表だけを検索する場合を比較します。`MATCH_ANY` は親文書を選ぶので本文・図も検索対象です。期待値は102/c01（1.0）。

```python
client.search(collection_name=context_collection, data=[q1], anns_field="blocks[emb]",
              filter='MATCH_ANY(blocks, $[kind] == "table")', limit=1,
              output_fields=fields, search_params=cosine, consistency_level="Strong")
```

`element_filter` は表そのものに検索を限定します。同じ振動のq1でも、今度は101/t01（0.28）が返る想定です。スコアは低くても条件に一致する要素が検索対象になります。

```python
client.search(collection_name=context_collection, data=[q1], anns_field="blocks[emb]",
              filter='element_filter(blocks, $[kind] == "table")', limit=1,
              output_fields=fields, search_params=cosine, consistency_level="Strong")
```

続いて、流量に変化がないという症状（q3）から、過去の測定記録を検索します。期待値は101/t01（0.96）です。

```python
table_hits = client.search(collection_name=context_collection, data=[q3], anns_field="blocks[emb]",
              filter='element_filter(blocks, $[kind] == "table" && $[section] == "result")', limit=1,
              output_fields=fields, search_params=cosine, consistency_level="Strong")
table_hits
```

### 3.2 図表の根拠と周辺の本文を取得する

表の測定値は測定条件と一緒に読む必要があります。ヒットした親IDで報告書を取得し、offsetで表を特定して、同じsectionの本文も取得します。小さなサンプルなのでblocks全体を取得します。本番では不要なベクトル・長い本文の転送を避ける設計も必要です。

```python
hit = table_hits[0][0]
parent = client.query(collection_name=context_collection, filter=f'doc_id == {hit["doc_id"]}',
                      output_fields=["title", "blocks"], consistency_level="Strong")[0]
matched = parent["blocks"][hit["offset"]]
for b in parent["blocks"]:
    if b["section"] == matched["section"]:
        print(f'[{hit["doc_id"]}/{b["block_id"]} p.{b["page"]}] {b["content"]}\n')
```

期待値：c05、t01、c06。StructArrayが文脈を自動理解するわけではなく、親IDとsectionからアプリが文脈を選びます。

### 3.3 現場写真から類似する過去の損傷写真を探す

独立したQuery画像は `samples/query_damage.png` です。登録データには入れません。まず画像空間の人工ベクトルで検索を検証します。画像ピクセルからEmbeddingを計算する手順は後半にあります。

```python
display(Image(filename="samples/query_damage.png", width=150))
q_image = [1.0, 0.0, 0.0, 0.0]
image_hits = client.search(collection_name=context_collection, data=[q_image], anns_field="blocks[image_emb]",
                           filter='element_filter(blocks, $[has_image] == true)', limit=3,
                           output_fields=fields + ["blocks[asset]"], search_params=cosine, consistency_level="Strong")
image_hits
```

`has_image=True` の要素のみを検索します。期待値：101/f02（0.96）、104/f01（0.6）、102/f01（0.28）。画像検索の後、報告書を取得します。画像の類似度は原因の確定を意味しません。

```python
hit = image_hits[0][0]
parent = client.query(collection_name=context_collection, filter=f'doc_id == {hit["doc_id"]}',
                      output_fields=["title", "blocks"], consistency_level="Strong")[0]
photo = parent["blocks"][hit["offset"]]
display(Image(filename=photo["asset"], width=150))
for b in parent["blocks"]:
    print(f'[{hit["doc_id"]}/{b["block_id"]} p.{b["page"]}] {b["content"]}\n')
```

### 3.4 図表の説明も文書スコアに寄与する

Query Aの3観点を同じままBに対して検索します。101では図の説明と表が各観点の最大値となり、人工ベクトル上のMaxSimは2.4から2.88に変わります。図表を加えれば実際の検索精度が必ず上がるという意味ではありません。本文と図表の重複や長い文書の候補数の影響も評価してください。

```python
client.search(collection_name=context_collection, data=[query], anns_field="blocks[emb_list]",
              limit=4, output_fields=["title"], search_params=maxsim, consistency_level="Strong")
```

### 3.5 症状テキストと現場写真を合わせて報告書を検索する

テキストモデルと画像モデルのベクトルは直接比較しません。それぞれの検索結果をRRFで統合します。文書単位のMaxSimリクエストと要素単位の画像検索を組み合わせるため、画像の候補も親IDに集約され、最終結果は報告書単位となります。デフォルトの集約はmaxです。最終結果から個別画像のoffsetを取得するには再検索します。同じStructArray内の2つの要素レベル検索だけを融合すると要素単位になるため、別々の要素（症状と写真）の証拠を報告書レベルで統合する本例とは異なります。

```python
text_req = AnnSearchRequest(data=[query], anns_field="blocks[emb_list]", param=maxsim, limit=4)
image_req = AnnSearchRequest(data=[q_image], anns_field="blocks[image_emb]", param=cosine,
                             expr='element_filter(blocks, $[has_image] == true)', limit=4)
client.hybrid_search(collection_name=context_collection, reqs=[text_req, image_req],
                     ranker=RRFRanker(), limit=4, output_fields=["title"], consistency_level="Strong")
```

## 4. 任意：実際の日本語テキスト・画像Embeddingで試す

ここからは実際にモデルを動かします。本文と図表の説明は multilingual-e5-small（384次元）、写真は CLIP ViT-B/32（512次元）を使います。有料APIは不要ですが、初回はモデルのダウンロードが必要です。モデルは故障診断用に学習・検証されたものではありません。ここでは実際の入出力を試すためのサンプルであり、順位は保証しません。

人工ベクトルのCollectionには別次元のベクトルを入れられないため、新しいCollectionを1つ作ります。Step 0〜3 の変数とデータを再利用します。

```python
%pip install sentence-transformers transformers torch pillow
```

```python
from sentence_transformers import SentenceTransformer
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from PIL import Image as PILImage
import torch

text_model = SentenceTransformer("intfloat/multilingual-e5-small")
image_model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").eval()
processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
```

```python
from copy import deepcopy
real_rows = deepcopy(rows)
for r in real_rows:
    text_vectors = text_model.encode(["passage: " + b["content"] for b in r["blocks"]],
                                    normalize_embeddings=True).tolist()
    for b, vec in zip(r["blocks"], text_vectors):
        b["emb"] = vec
        b["emb_list"] = vec
        if b["has_image"]:
            inputs = processor(images=PILImage.open(b["asset"]).convert("RGB"), return_tensors="pt")
            with torch.no_grad():
                feat = image_model(**inputs).image_embeds
            b["image_emb"] = torch.nn.functional.normalize(feat, dim=-1)[0].tolist()
        else:
            b["image_emb"] = [0.0] * 511 + [1.0]

real_q = text_model.encode("query: " + query_text, normalize_embeddings=True).tolist()
real_parts = text_model.encode(["query: " + t for t in query_texts], normalize_embeddings=True).tolist()
real_query = EmbeddingList()
for vec in real_parts:
    real_query.add(vec)
inputs = processor(images=PILImage.open("samples/query_damage.png").convert("RGB"), return_tensors="pt")
with torch.no_grad():
    feat = image_model(**inputs).image_embeds
real_image_q = torch.nn.functional.normalize(feat, dim=-1)[0].tolist()
print(len(real_q), len(real_image_q))
```

Schemaのベクトル次元を変え、画像のない要素にも512次元の非ゼロダミーベクトルを設定し、同じStructArrayの設計でデータを投入します。

```python
real_collection = "fault_real_" + suffix
schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
schema.add_field("doc_id", DataType.INT64, is_primary=True)
schema.add_field("title", DataType.VARCHAR, max_length=512)
schema.add_field("equipment", DataType.VARCHAR, max_length=64)
block = client.create_struct_field_schema()
for name in ["block_id", "kind", "section", "asset"]:
    block.add_field(name, DataType.VARCHAR, max_length=256)
block.add_field("page", DataType.INT64)
block.add_field("content", DataType.VARCHAR, max_length=4096)
block.add_field("emb", DataType.FLOAT_VECTOR, dim=384)
block.add_field("emb_list", DataType.FLOAT_VECTOR, dim=384)
block.add_field("image_emb", DataType.FLOAT_VECTOR, dim=512)
block.add_field("has_image", DataType.BOOL)
schema.add_field("blocks", DataType.ARRAY, element_type=DataType.STRUCT,
                 struct_schema=block, max_capacity=32)

index = client.prepare_index_params()
for field, metric in [("emb", "COSINE"), ("emb_list", "MAX_SIM_COSINE"), ("image_emb", "COSINE")]:
    index.add_index(field_name=f"blocks[{field}]", index_type="HNSW",
                    metric_type=metric, params={"M": 16, "efConstruction": 200})
client.create_collection(collection_name=real_collection, schema=schema, index_params=index)
client.insert(collection_name=real_collection, data=real_rows)
client.load_collection(collection_name=real_collection)
```

実際の症状文全体で要素検索し、分割した症状で文書単位検索します。人工ベクトルと違って意味の一致・順位を事前に決めません。

```python
client.search(collection_name=real_collection, data=[real_q], anns_field="blocks[emb]",
              filter='element_filter(blocks, $[section] == "symptom" && $[kind] == "text")',
              limit=3, output_fields=fields, search_params=cosine, consistency_level="Strong")
```

```python
client.search(collection_name=real_collection, data=[real_query], anns_field="blocks[emb_list]",
              limit=4, output_fields=["title"], search_params=maxsim, consistency_level="Strong")
```

画像ピクセルから得たベクトルで検索し、親IDとoffsetから画像と報告書の内容を取得します。

```python
real_image_hits = client.search(collection_name=real_collection, data=[real_image_q], anns_field="blocks[image_emb]",
                                filter='element_filter(blocks, $[has_image] == true)', limit=3,
                                output_fields=fields + ["blocks[asset]"], search_params=cosine, consistency_level="Strong")
for hit in real_image_hits[0]:
    parent = next(r for r in real_rows if r["doc_id"] == hit["doc_id"])
    photo = parent["blocks"][hit["offset"]]
    print(hit["doc_id"], hit["distance"], photo["content"])
    display(Image(filename=photo["asset"], width=150))
```

```python
text_req = AnnSearchRequest(data=[real_query], anns_field="blocks[emb_list]", param=maxsim, limit=4)
image_req = AnnSearchRequest(data=[real_image_q], anns_field="blocks[image_emb]", param=cosine,
                             expr='element_filter(blocks, $[has_image] == true)', limit=4)
client.hybrid_search(collection_name=real_collection, reqs=[text_req, image_req],
                     ranker=RRFRanker(), limit=4, output_fields=["title"], consistency_level="Strong")
```

## 5. まとめ

| 要件 | StructArray の使い方 |
|---|---|
| 症状に近い文章を探す | Element-level Search |
| 報告書の重複を避ける | 親PKでGrouping |
| 複数症状をまとめて文書を選ぶ | EmbeddingList + MaxSim |
| 図・表・写真だけを検索する | element_filter + 対応するベクトル |
| ヒットした根拠と関連本文を取得 | 親ID + offset + section / block_id |
| 症状と写真を合わせて事例を探す | Entity-level MaxSim + Element-level Image Search + RRF |

ポイントは検索する単位と取得したい情報の単位を分けることです。StructArrayは親子関係を1行で管理し、同じデータモデルで文書単位・要素単位を選べるようにします。Flat Schemaでも親IDを用いた文脈展開は可能であり、長大な報告書やチャンク単位の更新が多い場合には従来設計も有力です。MaxSim用ベクトルの重複、配列容量、更新・転送コストも考慮してください。

## 参考資料
- [StructArray Overview](https://milvus.io/docs/array-of-structs.md)
- [Create a StructArray Field](https://milvus.io/docs/create-structarray-field.md)
- [Index StructArray Fields（要素単位NULLを含む）](https://milvus.io/docs/index-structarray-fields.md)
- [Insert Data into StructArray Fields](https://milvus.io/docs/insert-data-into-structarray-fields.md)
- [Basic Vector Search](https://milvus.io/docs/basic-vector-search-with-structarray.md)
- [Filtered Search](https://milvus.io/docs/filtered-search-with-structarray.md)
- [Grouping Search](https://milvus.io/docs/grouping-search-with-structarray.md)
- [Hybrid Search with StructArray](https://milvus.io/docs/hybrid-search-with-structarray.md)
- [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) / [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)

## 後片付け（任意）
削除する場合のみコメントを外してください。

```python
# client.drop_collection(collection_name=text_collection)
# client.drop_collection(collection_name=context_collection)
# client.drop_collection(collection_name=real_collection)  # Step 4を実行した場合のみ
client.close()
```

## Milvus 日本ユーザー会・お問い合わせ

StructArray や文書検索、Milvus / Zilliz Cloud に関するご質問・技術相談、情報交換はお気軽にどうぞ。

[Milvus 日本ユーザー会の Slack に参加する](https://join.slack.com/t/milvus-japan/shared_invite/zt-4jndum9qd-yzoc8S9lWelrYpi5L6myfw)