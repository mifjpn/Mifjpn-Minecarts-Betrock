from pathlib import Path
import numpy as np
from PIL import Image

from cart_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

Resample = getattr(Image, "Resampling", Image)

MINECART_ITEMS = [
    ("minecart",               ["minecart_normal", "minecart"],                      "none",   (0.45, 0.48, 0.52), (0.30, 0.32, 0.36), 235,   0, 101),
    ("chest_minecart",         ["minecart_chest", "chest_minecart"],                 "chest",  (0.68, 0.48, 0.22), (0.86, 0.78, 0.32),   0,   0, 137),
    ("hopper_minecart",        ["minecart_hopper", "hopper_minecart"],               "hopper", (0.34, 0.36, 0.40), (0.24, 0.26, 0.29), 232,   0, 173),
    ("tnt_minecart",           ["minecart_tnt", "tnt_minecart"],                     "tnt",    (0.82, 0.18, 0.16), (0.94, 0.92, 0.88),   0,   0, 211),
    ("command_block_minecart", ["minecart_command_block", "command_block_minecart"], "cmd",    (0.76, 0.50, 0.34), (0.32, 0.92, 0.78),  40, 195, 251),
]


def synthesize_entity_minecart_256x128_pbr(pack_root: Path):
    ent_dir = pack_root / "textures" / "entity"
    w, h_px = 256, 128
    ux = np.linspace(0.0, 64.0, w, endpoint=False, dtype=np.float32)
    vy = np.linspace(0.0, 32.0, h_px, endpoint=False, dtype=np.float32)
    v, u = np.meshgrid(vy, ux, indexing="ij")

    xn, yn = u / 64.0, v / 32.0
    brushed = fbm_2d(xn * 38.0, yn * 16.0, octaves=4, seed=307)
    wear = fbm_2d(xn * 14.0 + 2.1, yn * 14.0 + 1.3, octaves=4, seed=347)

    steel = np.array([0.42, 0.45, 0.49], dtype=np.float32) * (0.76 + 0.36 * brushed[..., None]) * (0.88 + 0.20 * wear[..., None])

    in_walls = (u < 38.0) & (v < 10.2)
    in_floor = (u < 44.5) & (v >= 10.0) & (v < 28.5)

    wall_rib = in_walls & ((np.abs((u % 4.0) - 2.0) < 0.22) | (v < 0.9) | (np.abs(v - 9.4) < 0.4))
    rivet_grid = (
        (in_walls & (np.abs((u % 2.0) - 1.0) < 0.24) & ((np.abs(v - 2.6) < 0.24) | (np.abs(v - 9.1) < 0.24)))
        | (in_floor & (np.abs((u % 3.0) - 1.5) < 0.24) & (np.abs((v % 3.0) - 1.5) < 0.24))
    )
    floor_tread = in_floor & (np.sin((u + v) * np.pi * 1.5) > 0.55)

    rgb = steel.copy()
    rgb = np.where(wall_rib[..., None], np.clip(rgb * 1.14, 0.0, 1.0), rgb)
    rgb = np.where(floor_tread[..., None], np.clip(rgb * 0.88, 0.0, 1.0), rgb)
    rgb = np.where(rivet_grid[..., None], np.clip(rgb * 1.26, 0.0, 1.0), rgb)

    in_wheel_zone = (u >= 44.0) & (v < 20.0)
    wx, wy = (u - 54.0) / 8.0, (v - 10.0) / 8.0
    wr = np.sqrt(wx * wx + wy * wy)
    wang = np.arctan2(wy, wx)
    spokes = np.abs(np.sin(wang * 3.0)) < 0.26

    flange_rim = (wr >= 0.72) & (wr <= 1.05)
    inner_dish = (wr > 0.26) & (wr < 0.72)
    brass_hub = wr <= 0.26

    wheel_iron = np.array([0.26, 0.28, 0.31], np.float32) * (0.80 + 0.32 * wear[..., None])
    shiny_tread = np.array([0.74, 0.77, 0.82], np.float32) * (0.84 + 0.24 * brushed[..., None])
    hub_brass = np.array([0.76, 0.60, 0.26], np.float32) * (0.82 + 0.28 * wear[..., None])

    w_col = np.where(flange_rim[..., None], shiny_tread, wheel_iron * np.where(spokes[..., None], 1.18, 0.76))
    w_col = np.where(brass_hub[..., None], hub_brass, w_col)
    rgb = np.where(in_wheel_zone[..., None], np.clip(w_col, 0.0, 1.0), rgb)

    in_axle_zone = (u >= 44.0) & (v >= 20.0)
    axle_col = np.array([0.24, 0.25, 0.28], np.float32) * (0.78 + 0.34 * brushed[..., None])
    rgb = np.where(in_axle_zone[..., None], np.clip(axle_col, 0.0, 1.0), rgb)

    h_map = np.full((h_px, w), 0.50, dtype=np.float32) + brushed * 0.10
    h_map = np.where(wall_rib, h_map + 0.12, h_map)
    h_map = np.where(floor_tread, h_map + 0.06, h_map)
    h_map = np.where(rivet_grid, 0.86, h_map)
    h_map = np.where(in_wheel_zone & flange_rim, 0.78, h_map)
    h_map = np.where(in_wheel_zone & inner_dish, np.where(spokes, 0.64, 0.34), h_map)
    h_map = np.where(in_wheel_zone & brass_hub, 0.84, h_map)

    metal = np.where(in_wheel_zone & flange_rim, 245.0, np.where(in_wheel_zone & brass_hub, 240.0, 234.0))
    rough = np.where(in_wheel_zone & flange_rim, 28.0, np.where(in_wheel_zone & brass_hub, 38.0, np.clip(54.0 + (1.0 - wear) * 32.0, 36.0, 96.0)))

    rgba = np.concatenate([np.clip(np.rint(np.clip(rgb, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((h_px, w, 1), 255, dtype=np.uint8)], axis=-1)
    norm = height_to_normal_dx(h_map, strength=3.9)
    mer = np.stack([
        np.clip(np.rint(metal), 0, 255).astype(np.uint8),
        np.zeros((h_px, w), dtype=np.uint8),
        np.clip(np.rint(rough), 0, 255).astype(np.uint8),
        np.full((h_px, w), 255, dtype=np.uint8)
    ], axis=-1)
    save_pbr_triplet(ent_dir, "minecart", rgba, norm, mer)


def synthesize_minecart_item_128x_pbr(cargo_mode: str, c_prim, c_acc, c_met: int, c_em: int, seed: int, res: int = 128):
    ux = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    vy = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")

    n_m = fbm_2d((xx + 1.0) * 14.0, (yy + 1.0) * 14.0, octaves=4, seed=seed)
    n_c = fbm_2d((xx + 1.0) * 12.0, (yy + 1.0) * 12.0, octaves=4, seed=seed + 29)

    ty = np.clip((yy + 0.06) / 0.60, 0.0, 1.0)
    hw = 0.75 - 0.15 * ty
    in_tub = (yy >= -0.06) & (yy <= 0.54) & (np.abs(xx) <= hw)
    in_rim = (yy >= -0.13) & (yy <= -0.02) & (np.abs(xx) <= 0.78)
    in_inside = (yy >= -0.10) & (yy <= -0.01) & (np.abs(xx) <= 0.68)

    in_chassis = (yy >= 0.52) & (yy <= 0.62) & (np.abs(xx) <= 0.62)
    w1_d = ((xx + 0.40) / 0.21) ** 2 + ((yy - 0.62) / 0.21) ** 2
    w2_d = ((xx - 0.40) / 0.21) ** 2 + ((yy - 0.62) / 0.21) ** 2
    in_wheels = (w1_d <= 1.0) | (w2_d <= 1.0)
    in_flange = ((w1_d >= 0.58) & (w1_d <= 1.0)) | ((w2_d >= 0.58) & (w2_d <= 1.0))
    in_hubs = (w1_d <= 0.14) | (w2_d <= 0.14)

    mask = in_tub | in_rim | in_chassis | in_wheels
    rgb = np.zeros((res, res, 3), dtype=np.float32)
    h = np.zeros((res, res), dtype=np.float32)
    m_f = np.zeros((res, res), dtype=np.float32)
    e_f = np.zeros((res, res), dtype=np.float32)
    r_f = np.full((res, res), 180.0, dtype=np.float32)

    if cargo_mode != "none":
        in_cargo = (np.abs(xx) <= 0.48) & (yy >= -0.58) & (yy <= -0.04)
        cp = np.array(c_prim, dtype=np.float32) * (0.80 + 0.32 * n_c[..., None])
        ca = np.array(c_acc, dtype=np.float32) * (0.85 + 0.25 * n_c[..., None])
        c_col = cp.copy()
        c_em_mask = np.zeros((res, res), dtype=bool)
        if cargo_mode == "chest":
            band = (np.abs(yy + 0.34) <= 0.045) | (np.abs(xx) >= 0.42) | (yy <= -0.52)
            latch = (np.abs(xx) <= 0.07) & (np.abs(yy + 0.32) <= 0.08)
            c_col = np.where(band[..., None], cp * 0.72, c_col)
            c_col = np.where(latch[..., None], ca, c_col)
        elif cargo_mode == "hopper":
            in_cargo = (np.abs(xx) <= (0.50 - np.clip((yy + 0.58) * 0.35, 0.0, 0.22))) & (yy >= -0.58) & (yy <= -0.04)
            c_col = np.where((yy < -0.44)[..., None], cp * 1.15, cp * 0.88)
        elif cargo_mode == "tnt":
            white_band = np.abs(yy + 0.31) <= 0.11
            stripes = np.abs(np.sin(xx * 18.0)) < 0.22
            c_col = np.where(white_band[..., None], ca, cp * np.where(stripes[..., None], 0.82, 1.0))
        elif cargo_mode == "cmd":
            leds = (np.abs(xx) <= 0.24) & (np.abs(yy + 0.31) <= 0.12) & ((np.abs(np.sin(xx * 26.0)) > 0.45) | (np.abs(np.sin(yy * 26.0)) > 0.45))
            c_col = np.where(leds[..., None], ca, cp)
            c_em_mask = in_cargo & leds

        mask |= in_cargo
        shade_c = 0.76 + 0.32 * (1.0 - np.abs(xx) / 0.52)
        rgb = np.where(in_cargo[..., None], np.clip(c_col * shade_c[..., None], 0.0, 1.0), rgb)
        h = np.where(in_cargo, 0.58 + n_c * 0.14, h)
        m_f = np.where(in_cargo, float(c_met), m_f)
        e_f = np.where(c_em_mask, float(c_em), e_f)
        r_f = np.where(in_cargo, 62.0 if c_met > 100 else 156.0, r_f)

    cyl = np.sqrt(np.clip(1.0 - (xx / 0.80) ** 2, 0.0, 1.0))
    rivets = in_tub & ((np.abs(yy - 0.04) <= 0.024) | (np.abs(yy - 0.46) <= 0.024)) & (np.abs(np.sin(xx * 22.0)) > 0.82)
    ribs = in_tub & (np.abs(np.sin(xx * 11.0)) > 0.90)
    steel_col = np.array([0.52, 0.56, 0.61], np.float32) * (0.58 + 0.50 * cyl[..., None]) * (0.86 + 0.24 * n_m[..., None])

    rgb = np.where(in_tub[..., None], np.clip(steel_col * np.where((rivets | ribs)[..., None], 1.18, 1.0), 0.0, 1.0), rgb)
    rgb = np.where(in_rim[..., None], np.clip(steel_col * 1.16, 0.0, 1.0), rgb)
    if cargo_mode == "none":
        rgb = np.where(in_inside[..., None], np.clip(steel_col * 0.48, 0.0, 1.0), rgb)
    rgb = np.where(in_chassis[..., None], np.array([0.24, 0.26, 0.29], np.float32), rgb)

    h = np.where(in_tub, 0.52 + cyl * 0.24 + rivets.astype(np.float32) * 0.22 + ribs.astype(np.float32) * 0.10, h)
    h = np.where(in_rim, 0.78, h)
    m_f = np.where(in_tub | in_rim | in_chassis, 236.0, m_f)
    r_f = np.where(in_tub | in_rim | in_chassis, 48.0 + (1.0 - n_m) * 24.0, r_f)

    w_dish_col = np.array([0.28, 0.30, 0.34], np.float32) * (0.82 + 0.28 * n_m[..., None])
    w_flange_col = np.array([0.78, 0.82, 0.87], np.float32)
    w_hub_col = np.array([0.84, 0.66, 0.28], np.float32)

    rgb = np.where(in_wheels[..., None], np.clip(w_dish_col, 0.0, 1.0), rgb)
    rgb = np.where(in_flange[..., None], w_flange_col, rgb)
    rgb = np.where(in_hubs[..., None], w_hub_col, rgb)

    h = np.where(in_wheels, 0.62, h)
    h = np.where(in_flange, 0.84, h)
    h = np.where(in_hubs, 0.88, h)
    m_f = np.where(in_wheels, 242.0, m_f)
    e_f = np.where(in_wheels, 0.0, e_f)
    r_f = np.where(in_flange, 26.0, np.where(in_hubs, 36.0, np.where(in_wheels, 58.0, r_f)))

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    norm = height_to_normal_dx(h, strength=4.0)
    mer = np.stack([
        np.clip(np.rint(m_f), 0, 255).astype(np.uint8),
        np.clip(np.rint(e_f), 0, 255).astype(np.uint8),
        np.clip(np.rint(r_f), 0, 255).astype(np.uint8),
        np.full((res, res), 255, dtype=np.uint8)
    ], axis=-1)
    return rgba, norm, mer


def build_wheeled_minecarts_entity_and_attachables(pack_root: Path):
    synthesize_entity_minecart_256x128_pbr(pack_root)

    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    att_dir = pack_root / "attachables"
    items_dir = pack_root / "textures" / "items"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_carts"

    def _make_world_minecart_geo(geo_id: str):
        return {
            "description": {
                "identifier": geo_id,
                "texture_width": 64,
                "texture_height": 32,
                "visible_bounds_width": 3,
                "visible_bounds_height": 2.5,
                "visible_bounds_offset": [0, 0.5, 0]
            },
            "bones": [
                {"name": "root", "pivot": [0.0, 0.0, 0.0]},
                {
                    "name": "bottom",
                    "parent": "root",
                    "pivot": [0.0, 4.0, 0.0],
                    "rotation": [90.0, 0.0, 0.0],
                    "cubes": [{"origin": [-10.0, -4.0, -1.0], "size": [20.0, 16.0, 2.0], "uv": [0, 10]}]
                },
                {
                    "name": "back",
                    "parent": "root",
                    "pivot": [-9.0, 4.0, 0.0],
                    "rotation": [0.0, 270.0, 0.0],
                    "cubes": [{"origin": [-17.0, 2.0, -1.0], "size": [16.0, 8.0, 2.0], "uv": [0, 0]}]
                },
                {
                    "name": "front",
                    "parent": "root",
                    "pivot": [9.0, 4.0, 0.0],
                    "rotation": [0.0, 90.0, 0.0],
                    "cubes": [{"origin": [1.0, 2.0, -1.0], "size": [16.0, 8.0, 2.0], "uv": [0, 0]}]
                },
                {
                    "name": "right",
                    "parent": "root",
                    "pivot": [0.0, 4.0, -7.0],
                    "rotation": [0.0, 180.0, 0.0],
                    "cubes": [{"origin": [-8.0, 2.0, -8.0], "size": [16.0, 8.0, 2.0], "uv": [0, 0]}]
                },
                {
                    "name": "left",
                    "parent": "root",
                    "pivot": [0.0, 4.0, 7.0],
                    "cubes": [{"origin": [-8.0, 2.0, 6.0], "size": [16.0, 8.0, 2.0], "uv": [0, 0]}]
                },
                {
                    "name": "undercarriage",
                    "parent": "root",
                    "pivot": [0.0, 1.5, 0.0],
                    "cubes": [
                        {"origin": [-6.6, 0.6, -7.2], "size": [1.4,  1.4, 14.4], "uv": [46, 20]},
                        {"origin": [ 5.2, 0.6, -7.2], "size": [1.4,  1.4, 14.4], "uv": [46, 20]},
                        {"origin": [-7.4, 1.4, -6.2], "size": [14.8, 0.9,  1.2], "uv": [46, 20]},
                        {"origin": [-7.4, 1.4,  5.0], "size": [14.8, 0.9,  1.2], "uv": [46, 20]}
                    ]
                },
                {
                    "name": "wheel_fl",
                    "parent": "undercarriage",
                    "pivot": [5.9, 1.3, 6.9],
                    "cubes": [
                        {"origin": [3.9, -0.7, 6.3],  "size": [4.0, 4.0, 1.1],  "uv": [46, 2]},
                        {"origin": [3.5, -1.1, 6.05], "size": [4.8, 4.8, 0.35], "uv": [46, 2]}
                    ]
                },
                {
                    "name": "wheel_fr",
                    "parent": "undercarriage",
                    "pivot": [5.9, 1.3, -6.9],
                    "cubes": [
                        {"origin": [3.9, -0.7, -7.4], "size": [4.0, 4.0, 1.1],  "uv": [46, 2]},
                        {"origin": [3.5, -1.1, -6.4], "size": [4.8, 4.8, 0.35], "uv": [46, 2]}
                    ]
                },
                {
                    "name": "wheel_bl",
                    "parent": "undercarriage",
                    "pivot": [-5.9, 1.3, 6.9],
                    "cubes": [
                        {"origin": [-7.9, -0.7, 6.3],  "size": [4.0, 4.0, 1.1],  "uv": [46, 2]},
                        {"origin": [-8.3, -1.1, 6.05], "size": [4.8, 4.8, 0.35], "uv": [46, 2]}
                    ]
                },
                {
                    "name": "wheel_br",
                    "parent": "undercarriage",
                    "pivot": [-5.9, 1.3, -6.9],
                    "cubes": [
                        {"origin": [-7.9, -0.7, -7.4], "size": [4.0, 4.0, 1.1],  "uv": [46, 2]},
                        {"origin": [-8.3, -1.1, -6.4], "size": [4.8, 4.8, 0.35], "uv": [46, 2]}
                    ]
                }
            ]
        }

    write_json_nobom(models_dir / "minecart.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [
            _make_world_minecart_geo("geometry.minecart"),
            _make_world_minecart_geo("geometry.minecart.v1.8"),
        ]
    })

    wheel_spin = [0.0, 0.0, "q.modified_distance_moved * -42.0"]
    move_body = {
        "loop": True,
        "bones": {
            "root": {
                "position": [
                    "variable.rail_offset.x",
                    "variable.rail_offset.y",
                    "variable.rail_offset.z"
                ],
                "rotation": [
                    "0.0",
                    "0.0",
                    "q.hurt_time > 0 ? (math.sin(q.hurt_time * 57.3) * q.hurt_time * q.structural_integrity / 10.0 * q.hurt_direction) : 0.0"
                ]
            },
            "wheel_fl": {"rotation": wheel_spin},
            "wheel_fr": {"rotation": wheel_spin},
            "wheel_bl": {"rotation": wheel_spin},
            "wheel_br": {"rotation": wheel_spin}
        }
    }
    write_json_nobom(anim_dir / "mifjpn_minecart_entity.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.minecart.move": move_body,
            "animation.minecart.move.v1.0": move_body
        }
    })

    for has_cargo, geo_suffix in [(False, "empty"), (True, "loaded")]:
        bones = [
            {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
            {
                "name": "cart_tub",
                "parent": "root_item",
                "pivot": [0.0, 3.0, 0.0],
                "cubes": [
                    {"origin": [-3.2, 1.2, -4.2], "size": [6.4, 0.8, 8.4], "uv": [0, 0]},
                    {"origin": [-3.4, 1.8, -4.4], "size": [6.8, 3.2, 0.7], "uv": [0, 0]},
                    {"origin": [-3.4, 1.8,  3.7], "size": [6.8, 3.2, 0.7], "uv": [0, 0]},
                    {"origin": [-3.4, 1.8, -3.7], "size": [0.7, 3.2, 7.4], "uv": [0, 0]},
                    {"origin": [ 2.7, 1.8, -3.7], "size": [0.7, 3.2, 7.4], "uv": [0, 0]}
                ]
            },
            {
                "name": "wheels_front",
                "parent": "cart_tub",
                "pivot": [0.0, 1.0, -2.5],
                "cubes": [
                    {"origin": [-3.7,  0.0, -3.5], "size": [0.55, 2.0, 2.0], "uv": [32, 0]},
                    {"origin": [ 3.15, 0.0, -3.5], "size": [0.55, 2.0, 2.0], "uv": [32, 0]},
                    {"origin": [-3.3,  0.8, -2.7], "size": [6.6,  0.5, 0.5], "uv": [32, 0]}
                ]
            },
            {
                "name": "wheels_rear",
                "parent": "cart_tub",
                "pivot": [0.0, 1.0, 2.5],
                "cubes": [
                    {"origin": [-3.7,  0.0, 1.5], "size": [0.55, 2.0, 2.0], "uv": [32, 0]},
                    {"origin": [ 3.15, 0.0, 1.5], "size": [0.55, 2.0, 2.0], "uv": [32, 0]},
                    {"origin": [-3.3,  0.8, 2.3], "size": [6.6,  0.5, 0.5], "uv": [32, 0]}
                ]
            }
        ]
        if has_cargo:
            bones.append({
                "name": "cargo_block",
                "parent": "cart_tub",
                "pivot": [0.0, 4.5, 0.0],
                "cubes": [
                    {"origin": [-2.4, 2.2, -2.4], "size": [4.8, 4.5, 4.8], "uv": [0, 32]},
                    {"origin": [-0.6, 4.4, -2.6], "size": [1.2, 1.0, 5.2], "uv": [32, 32]}
                ]
            })

        write_json_nobom(models_dir / f"mifjpn_hand_minecart_{geo_suffix}.geo.json", {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": f"geometry.mifjpn.hand_minecart_{geo_suffix}",
                    "texture_width": 64,
                    "texture_height": 64,
                    "visible_bounds_width": 2,
                    "visible_bounds_height": 2,
                    "visible_bounds_offset": [0, 0.4, 0]
                },
                "bones": bones
            }]
        })

    write_json_nobom(anim_dir / "mifjpn_hand_minecarts.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.hand_minecart.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.9, -2.6, -1.7],
                        "rotation": [12.0, -28.0, -4.0],
                        "scale": 0.72
                    },
                    "wheels_front": {"rotation": ["q.walk_distance * -90.0", "0.0", "0.0"]},
                    "wheels_rear":  {"rotation": ["q.walk_distance * -90.0", "0.0", "0.0"]}
                }
            },
            "animation.mifjpn.hand_minecart.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.1, -1.5],
                        "rotation": [68.0, 18.0, 0.0],
                        "scale": 0.64
                    }
                }
            }
        }
    })

    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    for item_id, b_stems, c_mode, cp, ca, cmet, cem, seed in MINECART_ITEMS:
        rgba2d, norm2d, mer2d = synthesize_minecart_item_128x_pbr(c_mode, cp, ca, cmet, cem, seed, res=128)
        for st in set(b_stems):
            save_pbr_triplet(items_dir, st, rgba2d, norm2d, mer2d)

        n_m = fbm_2d(xx * 22.0, yy * 22.0, octaves=4, seed=seed + 300)
        n_c = fbm_2d(xx * 16.0, yy * 16.0, octaves=4, seed=seed + 333)

        st_arr = np.array([0.48, 0.52, 0.57], np.float32) * (0.78 + 0.34 * n_m[..., None])
        wh_arr = np.array([0.30, 0.32, 0.36], np.float32) * (0.80 + 0.32 * n_m[..., None])
        cp_arr = np.array(cp, dtype=np.float32) * (0.80 + 0.32 * n_c[..., None])
        ca_arr = np.array(ca, dtype=np.float32) * (0.85 + 0.25 * n_c[..., None])

        a_rgb = np.zeros((s, s, 3), dtype=np.float32)
        a_rgb = np.where(tl[..., None], np.clip(st_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(tr[..., None], np.clip(wh_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(bl[..., None], np.clip(cp_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(br[..., None], np.clip(ca_arr, 0.0, 1.0), a_rgb)

        a_h = np.where(tl | tr, 0.56 + n_m * 0.14, 0.54 + n_c * 0.14)
        a_m = np.where(tl | tr, 238.0, float(cmet)).astype(np.uint8)
        a_e = np.where(br, float(cem), 0.0).astype(np.uint8)
        a_r = np.where(tl | tr, 46.0, 62.0 if cmet > 100 else 156.0).astype(np.uint8)

        astem = f"cart3d_{item_id}"
        save_pbr_triplet(
            ent_tex_dir, astem,
            np.concatenate([np.clip(np.rint(a_rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1),
            height_to_normal_dx(a_h, strength=3.6),
            np.stack([a_m, a_e, a_r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
        )

        geo_id = "geometry.mifjpn.hand_minecart_empty" if c_mode == "none" else "geometry.mifjpn.hand_minecart_loaded"
        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_carts/{astem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": geo_id
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.hand_minecart.first_person",
                        "tp_hold": "animation.mifjpn.hand_minecart.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })


def build_pack_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)

    bg = (
        np.array([0.07, 0.08, 0.11], np.float32) * (1.0 - np.clip(r * 0.54, 0.0, 0.74))[..., None]
        + np.array([0.38, 0.28, 0.16], np.float32) * np.exp(-(r ** 2) * 2.1)[..., None] * 0.62
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.82, 0.68, 0.30], np.float32), bg)
    canvas = bg.copy()

    for fname, ang, sz, ox, oy in [
        ("minecart_chest.png",   10.0, 68,  4, 34),
        ("minecart_tnt.png",    -10.0, 68, 56, 34),
        ("minecart_normal.png",   0.0, 88, 20, 20),
    ]:
        im = Image.open(items_dir / fname).convert("RGBA").resize((sz, sz), Resample.LANCZOS).rotate(ang, resample=Resample.BICUBIC)
        sp = np.array(im, dtype=np.float32) / 255.0
        fg_a = sp[..., 3:4]
        sub = canvas[oy:oy + sz, ox:ox + sz]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - fg_a) + sp[..., :3] * fg_a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)