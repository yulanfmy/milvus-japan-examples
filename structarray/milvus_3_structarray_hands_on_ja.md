# Milvus 3.0 の StructArray を使ってみよう ― 商品画像検索の実装例

## はじめに

前回の記事「Milvus 3.0 の StructArray を徹底解説 ― 検索の粒度とデータモデルをどう設計するか」では、StructArray が解決する課題や、検索の仕組み、データモデルの設計について解説しました。

今回は実践編です。ECサイトの商品画像検索を題材に、Python で StructArray の各機能を試していきます。同じ商品データでも、商品全体を評価する場合と、個々の画像を検索する場合では、検索結果の順位が変わります。さらに、正面写真を持つ商品に絞ることと、正面写真だけを検索することの違いも確認します。

まずは4商品・8画像、4次元の人工ベクトルだけで検索の仕組みを確認します。基本編では Embedding Model や外部 API、画像ファイルは不要です。後半のオプションでは、同じ商品の PNG 画像から CLIP で実際に Embedding を生成し、画像検索も試します。コードは Jupyter Notebook のセル単位で上から順に実行できる構成にしています。独自の関数やランキング処理は使わず、MilvusClient の API を直接呼び出します。

## 実行環境

- Milvus OSS 3.0.7 / PyMilvus 3.0.4（[対応バージョン](https://github.com/milvus-io/milvus/releases/tag/v3.0.7)）
- Python 3.9 以上、Jupyter Notebook または VS Code
- 起動済みの Milvus Server（[セットアップ手順](https://milvus.io/docs/install_standalone-docker-compose.md)）
- Zilliz Cloud の場合は、対象クラスタの機能対応やインデックス設定を [Cloud Docs](https://docs.zilliz.com/docs/index-struct-array) で確認してください。

> 本記事のコードは公開仕様に基づく検証用サンプルです。Python の構文と人工ベクトルの期待スコアは確認済みですが、Milvus Server 上では未実行です。「期待結果」は実測ログではありません。

## 今回のデータモデル

1商品を1 Entity として登録し、複数の画像を `images` という StructArray に格納します。

```text
商品（product_id, product_name, category, price, title_vector）
 └─ images（StructArray）
      ├─ 画像0：image_id, angle, description, emb_list, emb
      ├─ 画像1：image_id, angle, description, emb_list, emb
      └─ ...
```

以下では、同じデータを使って MaxSim、Element-level Search、フィルタリング、Grouping、Hybrid Search の違いを確認します。

## 0. SDK のインストール
Jupyter のカーネルに対象バージョンをインストールします。

```python
%pip install pymilvus==3.0.4
```

## 1. 接続
接続先を変更してください。既存 Collection を削除しないよう、実行ごとに新しい名前を使います。

```python
from pymilvus import MilvusClient, DataType, AnnSearchRequest, RRFRanker
from pymilvus.client.embedding_list import EmbeddingList
from uuid import uuid4

client = MilvusClient(uri="http://localhost:19530", token="")
collection = "structarray_demo_" + uuid4().hex[:8]
print(collection)
print(client.list_collections())
```

## 2. Schema を定義する
1商品 = 1 Entity。`images` の中に複数の画像を保持します。
`emb_list` は商品単位の MaxSim 検索用、`emb` は画像単位の検索用です。どちらも各画像につき1本の4次元ベクトルを保持し、値は同じです。

| 子フィールド | Metric | 検索結果の単位 |
|---|---|---|
| `images[emb_list]` | `MAX_SIM_COSINE` | 商品 |
| `images[emb]` | `COSINE` | 画像 |

現在は同じベクトル子フィールドを両方の検索方式に対応するインデックスで同時に使用できないため、2つの子フィールドを定義します。両方の検索方式を使う場合はベクトルとインデックスの追加コストが発生しますが、どちらか一方だけであれば対応するフィールドだけで十分です。詳しくは [StructArray の制限事項](https://milvus.io/docs/structarray-limits.md) を参照してください。

`title_vector` は後半の Hybrid Search 用の商品タイトルの人工ベクトルです。

[Schema の公式ドキュメント](https://milvus.io/docs/create-structarray-field.md)

```python
schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
schema.add_field("product_id", DataType.INT64, is_primary=True)
schema.add_field("product_name", DataType.VARCHAR, max_length=128)
schema.add_field("category", DataType.VARCHAR, max_length=32)
schema.add_field("price", DataType.INT64)
schema.add_field("title_vector", DataType.FLOAT_VECTOR, dim=4)

image = client.create_struct_field_schema()
image.add_field("image_id", DataType.INT64)
image.add_field("angle", DataType.VARCHAR, max_length=16)
image.add_field("description", DataType.VARCHAR, max_length=128)
image.add_field("emb_list", DataType.FLOAT_VECTOR, dim=4)
image.add_field("emb", DataType.FLOAT_VECTOR, dim=4)

schema.add_field("images", DataType.ARRAY, element_type=DataType.STRUCT,
                 struct_schema=image, max_capacity=16)
client.create_collection(collection_name=collection, schema=schema)
client.describe_collection(collection)
```

## 3. Index を作成する
画像リストには `MAX_SIM_COSINE`、個別画像と商品タイトルには `COSINE` を指定します。検索方式の比較が目的のため、HNSW の基本設定に統一します。

[Index の公式ドキュメント](https://milvus.io/docs/index-structarray-fields.md)

```python
indexes = client.prepare_index_params()
indexes.add_index(field_name="images[emb_list]", index_name="list_idx",
                  index_type="HNSW", metric_type="MAX_SIM_COSINE",
                  params={"M": 16, "efConstruction": 200})
indexes.add_index(field_name="images[emb]", index_name="element_idx",
                  index_type="HNSW", metric_type="COSINE",
                  params={"M": 16, "efConstruction": 200})
indexes.add_index(field_name="title_vector", index_name="title_idx",
                  index_type="HNSW", metric_type="COSINE",
                  params={"M": 16, "efConstruction": 200})
client.create_index(collection_name=collection, index_params=indexes)
client.list_indexes(collection)
```

## 4. サンプルデータを登録する
前回の記事と同じ4商品・8画像を使います。Hybrid Search 用に商品タイトルベクトルを追加し、複数条件の検証用に黒いスニーカーの側面写真の説明を「白い靴底の側面」にしています。

| 商品ID | 商品名 | 画像 | 価格 |
|---|---|---|---:|
| 101 | 白いスニーカー | 正面・側面 | 8,900円 |
| 102 | 黒いスニーカー | 正面・側面・背面 | 9,900円 |
| 103 | ビジネスバッグ | 正面 | 12,000円 |
| 104 | リュックサック | 正面・側面 | 7,900円 |

画像ベクトルは人工データです。正面・側面などの意味を学習したベクトルではありません。

![サンプル商品画像（上段：1011、1012、1021、1022／下段：1023、1031、1041、1042）](images/product_samples.png)

上図は本デモ用に AI で生成した架空の商品画像です。左から右、上段から下段の順に画像 ID は `1011`、`1012`、`1021`、`1022`、`1023`、`1031`、`1041`、`1042` です。ZIP 内の `images/` に各画像を個別の PNG として収録しています。基本編の4次元ベクトルはこれらの画像から生成したものではありません。


```python
rows = [
    {
        "product_id": 101, "product_name": "白いスニーカー",
        "category": "靴", "price": 8900,
        "title_vector": [1.0, 0.0, 0.0, 0.0],
        "images": [
            {"image_id": 1011, "angle": "front", "description": "白い正面",
             "emb_list": [0.8, 0.6, 0.0, 0.0], "emb": [0.8, 0.6, 0.0, 0.0]},
            {"image_id": 1012, "angle": "side", "description": "靴底の側面",
             "emb_list": [0.6, 0.8, 0.0, 0.0], "emb": [0.6, 0.8, 0.0, 0.0]},
        ],
    },
    {
        "product_id": 102, "product_name": "黒いスニーカー",
        "category": "靴", "price": 9900,
        "title_vector": [0.6, 0.8, 0.0, 0.0],
        "images": [
            {"image_id": 1021, "angle": "front", "description": "黒い正面",
             "emb_list": [0.6, 0.0, 0.8, 0.0], "emb": [0.6, 0.0, 0.8, 0.0]},
            {"image_id": 1022, "angle": "side", "description": "白い靴底の側面",
             "emb_list": [1.0, 0.0, 0.0, 0.0], "emb": [1.0, 0.0, 0.0, 0.0]},
            {"image_id": 1023, "angle": "back", "description": "かかと",
             "emb_list": [0.0, 0.0, 1.0, 0.0], "emb": [0.0, 0.0, 1.0, 0.0]},
        ],
    },
    {
        "product_id": 103, "product_name": "ビジネスバッグ",
        "category": "バッグ", "price": 12000,
        "title_vector": [0.0, 0.0, 0.0, 1.0],
        "images": [
            {"image_id": 1031, "angle": "front", "description": "バッグ正面",
             "emb_list": [0.0, 0.0, 0.0, 1.0], "emb": [0.0, 0.0, 0.0, 1.0]},
        ],
    },
    {
        "product_id": 104, "product_name": "リュックサック",
        "category": "バッグ", "price": 7900,
        "title_vector": [0.0, 0.0, 1.0, 0.0],
        "images": [
            {"image_id": 1041, "angle": "front", "description": "リュック正面",
             "emb_list": [0.28, 0.96, 0.0, 0.0], "emb": [0.28, 0.96, 0.0, 0.0]},
            {"image_id": 1042, "angle": "side", "description": "リュック側面",
             "emb_list": [0.0, 0.0, 1.0, 0.0], "emb": [0.0, 0.0, 1.0, 0.0]},
        ],
    },
]
client.insert(collection_name=collection, data=rows)
client.flush(collection)
client.load_collection(collection)
```

登録結果を確認します。4商品が返り、101 の `images` に2要素が存在することを確認してください。

```python
client.query(collection_name=collection, filter="product_id > 0",
             output_fields=["product_id", "product_name", "images[image_id]", "images[angle]"],
             consistency_level="Strong")
```

## 5. Entity-level Search — 複数の Query ベクトルで商品を探す
`EmbeddingList` に2本のベクトルを入れ、商品の画像リスト全体との MaxSim を計算します。
対象は1万円以下の靴です。

| 商品 | q1 の最大類似度 | q2 の最大類似度 | 合計 |
|---|---:|---:|---:|
| 白いスニーカー (101) | 0.8 | 0.8 | 1.6 |
| 黒いスニーカー (102) | 1.0 | 0.0 | 1.0 |

**期待結果:** 101 → 102。商品単位で結果が返ります。各 Query ベクトルは独立して最良の要素を選ぶため、角度ごとの1対1対応は保証されません。

[Basic Search](https://milvus.io/docs/basic-vector-search-with-structarray.md)

```python
q1 = [1.0, 0.0, 0.0, 0.0]
q2 = [0.0, 1.0, 0.0, 0.0]
query = EmbeddingList()
query.add(q1)
query.add(q2)

parent_filter = 'category == "靴" && price <= 10000'
parent_fields = ["product_name", "price"]
image_fields = ["product_name", "images[image_id]", "images[angle]"]

entity_hits = client.search(
    collection_name=collection, data=[query], anns_field="images[emb_list]",
    filter=parent_filter, limit=2, output_fields=parent_fields,
    search_params={"metric_type": "MAX_SIM_COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
entity_hits
```

## 6. Element-level Search — 最も似た画像を探す
今度は q1 の1本だけで画像ごとに検索します。親の商品IDと一致した画像の `offset` を確認します（offset は0始まり）。

**期待結果:** 102 の側面画像（offset 1、1.0）が1位、101 の正面画像（offset 0、0.8）が2位。同じ商品が複数回返ることがあります。同点の順序は問いません。

```python
element_hits = client.search(
    collection_name=collection, data=[q1], anns_field="images[emb]",
    filter=parent_filter, limit=5, output_fields=image_fields,
    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
element_hits
```

## 7. MATCH_ANY — 正面写真を持つ商品を検索する
`MATCH_ANY` は、条件を満たす要素が一つでも存在する親 Entity を抽出する演算子です。検索対象のベクトルを条件に一致する要素だけに限定するわけではありません。正面写真を持つ商品に絞り込んだ場合でも、その商品の側面写真はベクトル検索の対象となり、類似度が最も高ければ検索結果として返されます。

**期待結果:** 102 の側面画像が依然として1位。

[StructArray Operators](https://milvus.io/docs/struct-array-operators.md)

```python
client.search(
    collection_name=collection, data=[q1], anns_field="images[emb]",
    filter=parent_filter + ' && MATCH_ANY(images, $[angle] == "front")',
    limit=2, output_fields=image_fields,
    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
```

### 7.2 複数条件を同じ画像に適用するか、商品全体に適用するか

複数の条件を組み合わせる場合、同じ要素が両方の条件を満たす必要があるのか、異なる要素がそれぞれの条件を満たせばよいのかを区別します。

**① 同じ画像が両方の条件を満たす必要がある場合**

```python
client.query(
    collection_name=collection,
    filter='MATCH_ANY(images, $[angle] == "front" && $[description] LIKE "白%")',
    output_fields=["product_id", "product_name"],
    consistency_level="Strong",
)
```

正面写真であり、かつ説明文が「白」で始まる写真が1枚以上ある商品を抽出します。

**期待結果:** 101 のみ。

**② 異なる画像がそれぞれの条件を満たしてもよい場合**

```python
client.query(
    collection_name=collection,
    filter='MATCH_ANY(images, $[angle] == "front") && MATCH_ANY(images, $[description] LIKE "白%")',
    output_fields=["product_id", "product_name"],
    consistency_level="Strong",
)
```

正面写真が1枚以上あり、説明文が「白」で始まる写真も1枚以上ある商品を抽出します。2つの条件を満たす写真は同じである必要はありません。

**期待結果:** 101、102（順不同）。

商品102（黒いスニーカー）の画像を確認すると、次の違いが分かります。

| 画像 | angle | description |
|---|---|---|
| 1021 | front | 黒い正面 |
| 1022 | side | 白い靴底の側面 |
| 1023 | back | かかと |

商品102は①にはマッチしませんが、②にはマッチします。①では1枚の画像が両方の条件を満たす必要があり、②では画像1021と1022がそれぞれの条件を満たしているからです。

## 8. element_filter — 正面写真だけを検索する
親ではなく、検索対象となる画像自体を絞ります。Step 7 との違いを比較してください。

| フィルタ | 商品の条件 | ベクトル検索の対象 |
|---|---|---|
| `MATCH_ANY` | 正面写真を持つ商品 | 該当商品のすべての画像 |
| `element_filter` | この例では正面写真が検索候補になる商品 | 正面写真のみ |

**期待結果:** 101 の正面画像（0.8）が1位、102 の正面画像（0.6）が2位。側面画像は返りません。

[Filtered Search](https://milvus.io/docs/filtered-search-with-structarray.md)

```python
front_hits = client.search(
    collection_name=collection, data=[q1], anns_field="images[emb]",
    filter=parent_filter + ' && element_filter(images, $[angle] == "front")',
    limit=2, output_fields=image_fields,
    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
front_hits
```

## 9. MATCH 系列 — 要素数で商品を絞る
ここでは検索スコアを使わず `query()` で親IDのみ確認します。`threshold=` は公式構文です。結果の順序は問いません。

### MATCH_ALL：全画像が背面以外
期待する商品ID: 101, 103, 104。

```python
client.query(collection_name=collection,
             filter='MATCH_ALL(images, $[angle] != "back")',
             output_fields=["product_id", "product_name"], consistency_level="Strong")
```

### MATCH_LEAST：背面以外が2枚以上
期待する商品ID: 101, 102, 104。

```python
client.query(collection_name=collection,
             filter='MATCH_LEAST(images, $[angle] != "back", threshold=2)',
             output_fields=["product_id", "product_name"], consistency_level="Strong")
```

### MATCH_MOST：背面以外が1枚以下
期待する商品ID: 103。

```python
client.query(collection_name=collection,
             filter='MATCH_MOST(images, $[angle] != "back", threshold=1)',
             output_fields=["product_id", "product_name"], consistency_level="Strong")
```

### MATCH_EXACT：背面以外がちょうど2枚
期待する商品ID: 101, 102, 104。

```python
client.query(collection_name=collection,
             filter='MATCH_EXACT(images, $[angle] != "back", threshold=2)',
             output_fields=["product_id", "product_name"], consistency_level="Strong")
```

## 10. Grouping Search — 画像検索結果を商品ごとにまとめる
Step 6 の検索に `group_by_field="product_id"` を加えるだけです。親主キーごとに最良の画像が残ります。

**期待結果:** 102 → 101（スコア1.0、0.8）。Step 5 の MaxSim と順位が逆になります。Grouping は複数 Query ベクトルの MaxSim を計算しません。

[Grouping Search](https://milvus.io/docs/grouping-search-with-structarray.md)

```python
grouped_hits = client.search(
    collection_name=collection, data=[q1], anns_field="images[emb]",
    filter=parent_filter, limit=2, group_by_field="product_id",
    output_fields=image_fields,
    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
grouped_hits
```

## 11. Hybrid Search — 商品タイトルと画像を組み合わせる
商品タイトルのベクトル検索と、画像リストの MaxSim 検索を RRF で統合します。両方の検索リクエストに親フィルタを指定します。どちらも商品単位なので collapse は不要です。

**期待結果:** 101 と102が商品単位で返り、101 が1位。RRF のスコアは Cosine や MaxSim の値そのものではありません。

[Hybrid Search](https://milvus.io/docs/hybrid-search-with-structarray.md)

```python
title_req = AnnSearchRequest(
    data=[q1], anns_field="title_vector", param={"metric_type": "COSINE", "params": {"ef": 64}},
    limit=2, expr=parent_filter,
)
list_req = AnnSearchRequest(
    data=[query], anns_field="images[emb_list]", param={"metric_type": "MAX_SIM_COSINE", "params": {"ef": 64}},
    limit=2, expr=parent_filter,
)
client.hybrid_search(collection_name=collection, reqs=[title_req, list_req],
                     ranker=RRFRanker(), limit=2, output_fields=parent_fields,
                     consistency_level="Strong")
```

### 11.2 画像単位の検索と商品単位の検索を統合する
画像のヒットを商品単位にまとめてから RRF で統合します。`element_scope` の `max` は返された画像ヒットの最高スコアを使います（省略時も max）。

**期待結果:** 101 と102が重複なく商品単位で返ります。タイトルと画像の順位が逆なので、この条件では RRF の同点があり得ます。

```python
image_req = AnnSearchRequest(
    data=[q1], anns_field="images[emb]", limit=5, expr=parent_filter,
    param={"metric_type": "COSINE", "params": {
        "ef": 64, "element_scope": {"collapse": {"strategy": "max"}}
    }},
)
client.hybrid_search(collection_name=collection, reqs=[title_req, image_req],
                     ranker=RRFRanker(), limit=2, output_fields=parent_fields,
                     consistency_level="Strong")
```

## 12. 従来の Flat Schema + Grouping と比較（任意）
同じ画像を1画像1行の Collection に登録します。商品情報は画像ごとに重複します。比較に必要なフィールドのみ保持します。

```python
flat = "flat_images_" + uuid4().hex[:8]
flat_schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
flat_schema.add_field("image_id", DataType.INT64, is_primary=True)
flat_schema.add_field("product_id", DataType.INT64)
flat_schema.add_field("product_name", DataType.VARCHAR, max_length=128)
flat_schema.add_field("category", DataType.VARCHAR, max_length=32)
flat_schema.add_field("price", DataType.INT64)
flat_schema.add_field("angle", DataType.VARCHAR, max_length=16)
flat_schema.add_field("emb", DataType.FLOAT_VECTOR, dim=4)
flat_indexes = client.prepare_index_params()
flat_indexes.add_index(field_name="emb", index_type="HNSW", metric_type="COSINE",
                       params={"M": 16, "efConstruction": 200})
client.create_collection(collection_name=flat, schema=flat_schema)
client.create_index(collection_name=flat, index_params=flat_indexes)
```

同じサンプルを平坦化します。画像8件になります。

```python
flat_rows = [
    {"image_id": im["image_id"], "product_id": row["product_id"],
     "product_name": row["product_name"], "category": row["category"],
     "price": row["price"], "angle": im["angle"], "emb": im["emb"]}
    for row in rows for im in row["images"]
]
client.insert(collection_name=flat, data=flat_rows)
client.flush(flat)
client.load_collection(flat)
```

**期待結果:** 102 → 101。Step 10 と同じ検索意図です。単一ベクトルで最良画像を探すなら、Flat Schema + Grouping も自然な選択です。

```python
client.search(collection_name=flat, data=[q1], anns_field="emb",
              filter=parent_filter, group_by_field="product_id", limit=2,
              output_fields=["product_id", "product_name", "angle"],
              search_params={"metric_type": "COSINE", "params": {"ef": 64}},
              consistency_level="Strong")
```

## 13. StructArray の子フィールドを部分更新する（任意・3.0.6以降）
商品101の先頭画像の説明のみ変更します。親全体を再送する必要はありません。これは API 上の部分更新であり、物理的なインプレース更新を意味しません。

**期待結果:** 101の先頭画像の説明が「白いスニーカーの正面」に変わり、2番目の画像はそのままです。

[FieldOp.path_replace API](https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/FieldOp/path_replace.md)

```python
from pymilvus import FieldOp

client.upsert(collection_name=collection,
              data=[{"product_id": 101, "images": [{"description": "白いスニーカーの正面"}]}],
              partial_update=True,
              field_ops={"images": FieldOp.path_replace("[0][description]")})
client.query(collection_name=collection, filter="product_id == 101",
             output_fields=["product_name", "images[description]"], consistency_level="Strong")
```

## 13.5 PNG 画像から Embedding を生成して検索する（任意）

ここまでは人工ベクトルで検索の意味を確認しました。次は ZIP に同梱した PNG 画像8枚から [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) を使って512次元の画像 Embedding を生成し、同じ StructArray の構造で検索してみます。初回はモデルのダウンロードが必要ですが、有料 API や API Key は不要です。CPU でも実行できます。

ZIP を展開し、Notebook と `images/` が同じディレクトリにある状態で実行してください。Step 1〜4 の `client`、`rows` とインポートを再利用します。4次元の既存 Collection には512次元のベクトルを登録できないため、新しい Collection を作ります。今回は画像検索だけなので `title_vector` は省略します。

### 13.5.1 ライブラリを追加する

```python
%pip install torch transformers pillow
```

### 13.5.2 PNG を読み込み、画像ベクトルを生成する

```python
from PIL import Image
from IPython.display import display
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
import torch

model_name = "openai/clip-vit-base-patch32"
processor = CLIPImageProcessor.from_pretrained(model_name)
model = CLIPVisionModelWithProjection.from_pretrained(model_name).eval()

image_ids = [1011, 1012, 1021, 1022, 1023, 1031, 1041, 1042]
photos = [Image.open(f"images/{image_id}.png").convert("RGB") for image_id in image_ids]
inputs = processor(images=photos, return_tensors="pt")
with torch.no_grad():
    features = model(**inputs).image_embeds
features = torch.nn.functional.normalize(features, dim=-1)
vectors = dict(zip(image_ids, features.tolist()))
print(features.shape)
```

**期待する形状:** `torch.Size([8, 512])`。画像ごとに1本のベクトルが得られます。[CLIP API リファレンス](https://huggingface.co/docs/transformers/en/model_doc/clip)

### 13.5.3 画像検索用の Collection を作る

```python
png_collection = "structarray_png_" + uuid4().hex[:8]
png_schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
png_schema.add_field("product_id", DataType.INT64, is_primary=True)
png_schema.add_field("product_name", DataType.VARCHAR, max_length=128)
png_schema.add_field("category", DataType.VARCHAR, max_length=32)
png_schema.add_field("price", DataType.INT64)

png_image = client.create_struct_field_schema()
png_image.add_field("image_id", DataType.INT64)
png_image.add_field("angle", DataType.VARCHAR, max_length=16)
png_image.add_field("description", DataType.VARCHAR, max_length=128)
png_image.add_field("emb_list", DataType.FLOAT_VECTOR, dim=512)
png_image.add_field("emb", DataType.FLOAT_VECTOR, dim=512)
png_schema.add_field("images", DataType.ARRAY, element_type=DataType.STRUCT,
                     struct_schema=png_image, max_capacity=16)

png_indexes = client.prepare_index_params()
png_indexes.add_index(field_name="images[emb_list]", index_type="HNSW",
                      metric_type="MAX_SIM_COSINE", params={"M": 16, "efConstruction": 200})
png_indexes.add_index(field_name="images[emb]", index_type="HNSW",
                      metric_type="COSINE", params={"M": 16, "efConstruction": 200})
client.create_collection(collection_name=png_collection, schema=png_schema)
client.create_index(collection_name=png_collection, index_params=png_indexes)
```

### 13.5.4 画像ベクトルを登録する

人工ベクトルを CLIP のベクトルに置き換えます。PNG 本体はローカルに置き、Milvus には画像 ID、メタデータ、Embedding を登録します。

```python
png_rows = [
    {
        "product_id": row["product_id"], "product_name": row["product_name"],
        "category": row["category"], "price": row["price"],
        "images": [
            {**im, "emb_list": vectors[im["image_id"]], "emb": vectors[im["image_id"]]}
            for im in row["images"]
        ],
    }
    for row in rows
]
client.insert(collection_name=png_collection, data=png_rows)
client.flush(png_collection)
client.load_collection(png_collection)
```

### 13.5.5 1枚の PNG で画像を検索する（Element-level Search）

白いスニーカーの正面画像を Query に使います。まず登録済みの画像を使って自己一致を確認します。

```python
display(Image.open("images/1011.png"))
png_hits = client.search(
    collection_name=png_collection, data=[vectors[1011]],
    anns_field="images[emb]", limit=3,
    output_fields=["product_name", "images[image_id]", "images[angle]"],
    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
png_hits
```

検索結果の画像を表示します。`id` は商品 ID、`offset` は商品内の画像の位置です。

```python
for hit in png_hits[0]:
    row = next(row for row in png_rows if row["product_id"] == hit["id"])
    image_id = row["images"][hit["offset"]]["image_id"]
    print(row["product_name"], image_id, hit["distance"])
    display(Image.open(f"images/{image_id}.png"))
```

同じ画像がインデックスに含まれるため、自己一致が上位に来ることを確認するためのテストです。未知の画像に対する検索精度を測るものではありません。

### 13.5.6 2枚の PNG で商品を検索する（Entity-level Search）

正面と側面の2枚の画像を Query Embedding List にします。各 Query に対して最も近い商品内の画像を探し、そのスコアを合計して商品単位でランキングします。

```python
display(Image.open("images/1011.png"), Image.open("images/1012.png"))
png_query = EmbeddingList()
png_query.add(vectors[1011])
png_query.add(vectors[1012])
client.search(
    collection_name=png_collection, data=[png_query],
    anns_field="images[emb_list]", limit=3,
    output_fields=["product_name", "price"],
    search_params={"metric_type": "MAX_SIM_COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
```

商品 ID 101 は Query の2枚をそのまま保持しているため、厳密な cosine MaxSim の理論値は約2です。実際の ANN の順位やスコアは実行して確認してください。

### 13.5.7 正面画像だけを対象に検索する

```python
client.search(
    collection_name=png_collection, data=[vectors[1011]],
    anns_field="images[emb]",
    filter='element_filter(images, $[angle] == "front")',
    limit=3, output_fields=["product_name", "images[image_id]", "images[angle]"],
    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    consistency_level="Strong",
)
```

結果の `angle` がすべて `front` であることを確認します。人工ベクトルの例とは異なり、自己一致以外の順位は事前に固定しません。

> この追加サンプルは CLIP と Milvus の公開 API に沿った実装例です。PNG の読み込み・画像 ID との対応と Python 構文は確認済みですが、モデル推論と Milvus Server での検索は未実行です。

## 14. 検索結果のまとめと後片付け

| 検索 | 期待する1位 | 粒度 |
|---|---|---|
| EmbeddingList + MaxSim | 101 (1.6) | 商品 |
| Element-level | 102 側面 (1.0) | 画像 |
| MATCH_ANY + Element-level | 102 側面 (1.0) | 画像 |
| element_filter + Element-level | 101 正面 (0.8) | 画像 |
| StructArray Grouping | 102 (1.0) | 商品ごとに最良画像 |
| Flat + Grouping | 102 (1.0) | 商品ごとに最良画像 |
| Hybrid (タイトル + MaxSim) | 101 | 商品 |

**商品単位で返すという点が同じでも、MaxSim と Grouping は評価方法が異なります。** 複数の Query ベクトルそれぞれに対する最良の一致を総合して評価するのか、単一 Query ベクトルに対する最良の画像で評価するのかを、ユースケースに応じて選択します。

上記は人工ベクトルから計算した期待値です。ANN の結果・戻り値の形状・更新 API の動作は実際に実行して確認してください。TokenANN/MUVERA/LEMUR の比較、Schema Evolution（子フィールドの追加・削除）、性能測定は、この最小検索デモの対象外です。

必要な場合のみコメントを外して、この Notebook で新規作成した Collection を削除してください。Step 12 をスキップした場合は flat の削除もスキップしてください。

```python
# client.drop_collection(collection_name=collection)
# client.drop_collection(collection_name=flat)
# client.drop_collection(collection_name=png_collection)  # Step 13.5 を実行した場合のみ
client.close()
```

## おわりに

StructArray を使うと、商品と画像の関係をひとつの Entity にまとめたまま、検索の目的に応じて商品単位と画像単位を使い分けられます。一方で、単一ベクトルによる画像検索と商品ごとの重複排除だけで十分であれば、従来の Flat Schema と Grouping Search も有効な設計です。

まずはこの小さなデータセットで検索結果の違いを確認し、そのうえで実際の Embedding と業務データを使って、検索精度、レイテンシ、インデックスサイズを比較してみてください。

## 参考資料

- [StructArray Overview](https://milvus.io/docs/array-of-structs.md)
- [Milvus 3.0 StructArray: Multi-Vector Search Within One Entity](https://milvus.io/blog/milvus-3-0-structarray.md)
- [Milvus 3.0.7 Release Notes](https://github.com/milvus-io/milvus/releases/tag/v3.0.7)
- [Milvus 日本コミュニティ](https://milvus.connpass.com/)

## Milvus 日本ユーザー会・お問い合わせ

StructArray の使い方や Milvus / Zilliz Cloud に関するご質問、ユースケースや検索基盤の設計に関するご相談などがありましたら、お気軽に Milvus 日本ユーザー会の Slack にご参加ください。情報交換や技術ディスカッションも歓迎です！

👉 [Milvus 日本ユーザー会の Slack に参加する](https://join.slack.com/t/milvus-japan/shared_invite/zt-4jndum9qd-yzoc8S9lWelrYpi5L6myfw)