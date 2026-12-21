# Mifjpn Wheeled 3D Minecarts & Steel PBR — Bedrock Edition

![Bedrock](https://img.shields.io/badge/Bedrock_%26_Pocket-26.0%2B-0078D4?style=flat-square)
![Engine](https://img.shields.io/badge/min__engine__version-1.26.0-1f6feb?style=flat-square)
![Minecarts](https://img.shields.io/badge/3D_Wheels-Entity_Rolling_Axles_%2B_5_Attachables-d97706?style=flat-square)
![Pipeline](https://img.shields.io/badge/RenderDragon-Vibrant_Visuals_PBR-8957e5?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

Procedural **Rotating Flanged Cast-Iron 3D Wheels on All Minecart Entities, 5 Handheld 3D Wheeled Carts & 256x128 Riveted Steel PBR (`Mifjpn-Minecarts-Bedrock.mcpack`)** engineered from scratch for **Minecraft Bedrock & Pocket Edition 26.0+** (`min_engine_version: 1.26.0`, RenderDragon / Vibrant Visuals).

外部画像や第三者モデルを使用せず、**ワールド上を走る全トロッコ（通常・チェスト・ホッパー・TNT・コマンドブロック付き）の下部に前後車軸と走行連動で回転するフランジ付き鋳鉄4輪を装備する統合版ネイティブ 3D ジオメトリ＆Molang アニメーション**、手持ち5種の車輪付き 3D Attachable、および 256×128 リベット鋼板／真鍮ハブ PBR を `NumPy` + `Pillow` から自動合成するパック（MITライセンス）です。

---

## Key Features / 技術仕様

* **Distance-Driven Rolling 3D Flanged Wheels (`models/entity/minecart.geo.json` + `animation.minecart.move`)**
  * Preserves the standard Bedrock 5-plate tub bone layout (`bottom`, `front`, `back`, `left`, `right`) for cargo blocks and passenger seating while adding `undercarriage` axles and 4 rotating flanged rail wheels (`q.modified_distance_moved * -42.0`).
* **5 Handheld 3D Wheeled Minecart Attachables (`attachables/*.attachable.json`)**
  * Covers `minecart`, `chest_minecart`, `hopper_minecart`, `tnt_minecart`, and `command_block_minecart` with walk-driven wheel rotation.
* **256×128 Entity Riveted Steel & Brass-Hub Wheel PBR + 128×128 Item Icons PBR**
  * Polished rail-contact wheel treads (`M=245, R=28`), brass bearing hubs (`M=240, R=38`), and riveted rolled-steel plates (`M=234, R=36..96`).

---

## License

MIT License