"""
AI 局部定向渲染与特征迁移系统 — 电商床品 Demo
展示 SD + ControlNet + IP-Adapter + Inpainting 混合管线逻辑（无真实生图 API）
"""

import io
import time
from datetime import datetime

import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# ──────────────────────────────────────────────
# 页面配置
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="床品 AI 定向渲染系统",
    page_icon="🛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# 全局常量：颜色映射 / Mock 结果图 / Prompt 模板
# ──────────────────────────────────────────────
B_SIDE_COLOR_MAP = {
    "不替换": None,
    "莫兰迪粉": "#C4A4A4",
    "蒂芙尼蓝": "#81D8D0",
    "珍珠白": "#F5F0EB",
}

LOGO_POSITION_MAP = {
    "被套右下角": {"region": "duvet_B_bottom_right", "bbox": [0.72, 0.68, 0.95, 0.92]},
    "枕头左上角": {"region": "pillow_A_top_left", "bbox": [0.05, 0.08, 0.28, 0.32]},
    "枕头居中": {"region": "pillow_A_center", "bbox": [0.35, 0.12, 0.65, 0.38]},
}

PROMPT_TEMPLATE = """\
# ═══ 系统级 Prompt（自动生成，含变量占位符）═══

## 正向 Prompt (Positive)
{positive_prompt}

## 负向 Prompt (Negative)
{negative_prompt}

## Regional Prompter 分区提示词
{regional_prompts}
"""

POSITIVE_BASE = (
    "masterpiece, best quality, 8k uhd, professional product photography, "
    "bedding set, {fabric_type}, soft natural lighting, clean white background, "
    "e-commerce hero shot, sharp focus, photorealistic"
)

NEGATIVE_BASE = (
    "lowres, bad anatomy, blurry, watermark, text, logo artifact, "
    "oversaturated, jpeg artifacts, deformed, duplicate, cropped"
)


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────
def inject_custom_css() -> None:
    """注入专业级 UI 样式"""
    st.markdown(
        """
        <style>
        /* 侧边栏标题 */
        [data-testid="stSidebar"] .block-container { padding-top: 1rem; }
        .sidebar-title {
            font-size: 1.15rem; font-weight: 700; color: #1E3A5F;
            border-left: 4px solid #4A90D9; padding-left: 10px; margin-bottom: 1rem;
        }
        /* 管线日志块 */
        .pipeline-log {
            background: #0D1117; color: #C9D1D9; font-family: 'Consolas', monospace;
            font-size: 0.82rem; padding: 16px; border-radius: 8px;
            border: 1px solid #30363D; line-height: 1.6; white-space: pre-wrap;
        }
        /* 步骤卡片 */
        .step-card {
            background: linear-gradient(135deg, #F8FAFC 0%, #EEF2FF 100%);
            border: 1px solid #CBD5E1; border-radius: 10px;
            padding: 14px 18px; margin-bottom: 10px;
        }
        .step-card h4 { margin: 0 0 6px 0; color: #1E40AF; font-size: 0.95rem; }
        .step-card p  { margin: 0; color: #475569; font-size: 0.85rem; }
        /* 模型节点标签 */
        .node-tag {
            display: inline-block; background: #1E293B; color: #38BDF8;
            font-family: monospace; font-size: 0.75rem;
            padding: 2px 8px; border-radius: 4px; margin: 2px;
        }
        /* 指标条 */
        .metric-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_uploaded_image(uploaded_file) -> Image.Image | None:
    """从 Streamlit 上传对象加载 PIL 图像（重置文件指针，避免二次读取失败）"""
    if uploaded_file is None:
        return None
    uploaded_file.seek(0)
    img = Image.open(uploaded_file).convert("RGB")
    uploaded_file.seek(0)
    return img.copy()


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """十六进制色值转 RGB 三元组"""
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _make_b_side_mask(size: tuple[int, int]) -> Image.Image:
    """
    模拟 SAM 分割出的 B 面（被套内侧）区域 Mask
    下半部分高亮，顶部渐变羽化 + 高斯模糊，贴近真实 inpaint mask 形态
    """
    w, h = size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    top = int(h * 0.48)
    feather_top = int(h * 0.36)
    draw.rectangle([0, top, w, h], fill=210)
    for y in range(feather_top, top):
        alpha = int(210 * (y - feather_top) / max(top - feather_top, 1))
        draw.line([(0, y), (w, y)], fill=alpha)
    return mask.filter(ImageFilter.GaussianBlur(radius=10))


def _blend_color_overlay(base: Image.Image, hex_color: str, mask: Image.Image, alpha: float) -> Image.Image:
    """将半透明颜色蒙版叠加到 base 上，仅在 mask 区域生效"""
    overlay = Image.new("RGB", base.size, hex_to_rgb(hex_color))
    # 将 mask 缩放至目标 alpha 强度
    scaled_mask = mask.point(lambda p: int(p * alpha))
    return Image.composite(overlay, base, scaled_mask)


def _paste_in_bbox(base: Image.Image, overlay: Image.Image, bbox_norm: list[float], opacity: float) -> Image.Image:
    """按归一化 bbox 将 overlay 缩放并粘贴到 base（模拟 Regional Prompter 区域注入）"""
    w, h = base.size
    x1, y1, x2, y2 = [int(v * dim) for v, dim in zip(bbox_norm, [w, h, w, h])]
    region_w, region_h = max(x2 - x1, 1), max(y2 - y1, 1)
    overlay = overlay.convert("RGBA")
    overlay.thumbnail((region_w, region_h), Image.Resampling.LANCZOS)
    if opacity < 1.0:
        alpha_layer = overlay.split()[3].point(lambda p: int(p * opacity))
        overlay.putalpha(alpha_layer)
    result = base.convert("RGBA")
    paste_x = x1 + (region_w - overlay.width) // 2
    paste_y = y1 + (region_h - overlay.height) // 2
    result.paste(overlay, (paste_x, paste_y), overlay)
    return result.convert("RGB")


def generate_mock_render(
    base: Image.Image,
    b_color: str,
    pattern_img: Image.Image | None = None,
    logo_img: Image.Image | None = None,
    logo_pos: str = "被套右下角",
) -> Image.Image:
    """
    基于底图 D 的 PIL 结构性 Mock 渲染
    模拟 B 面换色 / 花型 Inpaint / Logo 区域注入，保持与原图结构一致
    """
    result = base.copy().convert("RGB")

    # 模拟 KSampler 输出：轻微对比度与色彩增强
    result = ImageEnhance.Contrast(result).enhance(1.10)
    result = ImageEnhance.Color(result).enhance(1.06)
    result = ImageEnhance.Sharpness(result).enhance(1.08)

    b_side_mask = _make_b_side_mask(result.size)

    # B 面颜色替换：半透明色罩叠加
    if b_color != "不替换" and B_SIDE_COLOR_MAP[b_color]:
        result = _blend_color_overlay(result, B_SIDE_COLOR_MAP[b_color], b_side_mask, alpha=0.42)
    else:
        # 未选换色时：施加轻微暖色倾向，示意风格迁移
        warm_overlay = Image.new("RGB", result.size, (255, 248, 240))
        faint_mask = b_side_mask.point(lambda p: int(p * 0.12))
        result = Image.composite(warm_overlay, result, faint_mask)

    # 花型 Inpaint 模拟：中央区域低透明度叠加 Image C
    if pattern_img is not None:
        pattern = pattern_img.convert("RGBA")
        pw, ph = result.size
        pattern = pattern.resize((pw // 2, ph // 2), Image.Resampling.LANCZOS)
        alpha = pattern.split()[3].point(lambda p: int(p * 0.28))
        pattern.putalpha(alpha)
        canvas = result.convert("RGBA")
        px, py = (pw - pattern.width) // 2, (ph - pattern.height) // 2
        canvas.paste(pattern, (px, py), pattern)
        result = canvas.convert("RGB")

    # Logo Regional Prompter 模拟：按 bbox 注入 Image E
    if logo_img is not None:
        bbox = LOGO_POSITION_MAP[logo_pos]["bbox"]
        result = _paste_in_bbox(result, logo_img, bbox, opacity=0.88)

    return result


def generate_mask_preview(base: Image.Image, b_color: str) -> Image.Image:
    """生成 B 面 SAM Mask 可视化预览（原图 + 半透明红色分割区域）"""
    mask = _make_b_side_mask(base.size)
    preview = base.copy().convert("RGB")
    if b_color != "不替换" and B_SIDE_COLOR_MAP[b_color]:
        tint = Image.new("RGB", preview.size, hex_to_rgb(B_SIDE_COLOR_MAP[b_color]))
        scaled = mask.point(lambda p: int(p * 0.55))
        preview = Image.composite(tint, preview, scaled)
    else:
        red_tint = Image.new("RGB", preview.size, (220, 60, 60))
        scaled = mask.point(lambda p: int(p * 0.40))
        preview = Image.composite(red_tint, preview, scaled)
    return preview


def save_upload_preview(uploaded_file, key: str) -> dict | None:
    """解析上传文件，返回元信息供管线引用"""
    if uploaded_file is None:
        return None
    img = load_uploaded_image(uploaded_file)
    return {
        "name": uploaded_file.name,
        "size_kb": round(uploaded_file.size / 1024, 1),
        "width": img.width,
        "height": img.height,
        "key": key,
    }


def build_positive_prompt(fabric_hint: str, b_color: str, has_logo: bool, logo_pos: str) -> str:
    """根据用户输入动态拼装正向 Prompt"""
    parts = [POSITIVE_BASE.format(fabric_type=fabric_hint)]
    if b_color != "不替换":
        parts.append(f"B-side inner duvet color: {b_color}, matte fabric texture")
    if has_logo:
        parts.append(f"custom print logo at {logo_pos}, seamless integration")
    return ", ".join(parts)


def build_regional_prompts(b_color: str, logo_pos: str, has_logo: bool) -> str:
    """Regional Prompter 分区提示词块"""
    lines = [
        "[GLOBAL]  + masterpiece, product photo, bedding set",
        "[REGION:A] + pleated texture, embroidery detail, fabric fold structure  # IP-Adapter Image A",
        "[REGION:B] + style transfer, color palette, design language           # IP-Adapter Image B",
        "[REGION:C] + pattern overlay, floral motif, repeat tile               # Inpaint Image C",
    ]
    if b_color != "不替换":
        lines.append(f"[REGION:B-SIDE] + {b_color} solid color, soft cotton, no pattern  # SAM Mask")
    if has_logo:
        meta = LOGO_POSITION_MAP[logo_pos]
        bbox = meta["bbox"]
        lines.append(
            f"[REGION:LOGO@{logo_pos}] + brand logo print, sharp edges  "
            f"# Attention Mask bbox={bbox}"
        )
    return "\n".join(lines)


def build_model_pipeline_code(
    img_a: dict | None,
    img_b: dict | None,
    img_c: dict | None,
    img_d: dict | None,
    img_e: dict | None,
    b_color: str,
    logo_pos: str,
) -> str:
    """
    生成 ComfyUI Workflow 模拟代码块
    明确标注 Image A/B/C/D/E 各自走的 SD 子模块
    """
    a_name = img_a["name"] if img_a else "<未上传>"
    b_name = img_b["name"] if img_b else "<未上传>"
    c_name = img_c["name"] if img_c else "<未上传>"
    d_name = img_d["name"] if img_d else "<未上传>"
    e_name = img_e["name"] if img_e else "<未上传>"
    logo_meta = LOGO_POSITION_MAP.get(logo_pos, {})

    return f"""\
# ━━━━━━━━━ ComfyUI Workflow 模拟 — 节点拓扑 ━━━━━━━━━
#
#  [CheckpointLoader] ──► SDXL Base 1.0 + VAE
#         │
#         ├──► [IPAdapterApply] ◄── Image A: {a_name}
#         │         clip_vision: CLIP-ViT-H-14
#         │         weight_type: linear
#         │         weight: 0.85          # 结构权重 — 打褶/刺绣工艺
#         │         embeds_scaling: V only
#         │
#         ├──► [IPAdapterApply] ◄── Image B: {b_name}
#         │         weight: 0.65          # 风格权重 — 款式色调/设计语言
#         │         start_at: 0.0, end_at: 0.8
#         │
#         ├──► [ControlNetApply] ◄── Image D: {d_name}
#         │         controlnet: controlnet-sdxl-canny + depth
#         │         strength: 0.72        # 锁定床品外轮廓与透视
#         │         preprocessor: Canny(100,200) + MiDaS Depth
#         │
#         ├──► [VAEEncodeForInpaint] ◄── Image C: {c_name}
#         │         mask: auto_pattern_region (SAM segment)
#         │         denoise: 0.55         # 局部重绘 — 图案花型迁移
#         │
#         ├──► [SAMSegment + ColorMask]   # B 面颜色替换
#         │         target: duvet_inner_B_side
#         │         color: {b_color}
#         │         mask_blur: 8px
#         │
#         ├──► [RegionalPrompter + AttentionMask]  # Logo 指定位置
#         │         ref_image: {e_name}
#         │         region: {logo_meta.get("region", "N/A")}
#         │         bbox: {logo_meta.get("bbox", "N/A")}
#         │         mask_mode: attention_soft  # 单次生成锁定坐标
#         │
#         └──► [KSampler]
#                   steps: 30, cfg: 7.5, sampler: dpmpp_2m_sde
#                   scheduler: karras, seed: {{seed}}
#                   └──► [VAEDecode] ──► 最终渲染图
#
# 管线串联顺序: ControlNet(D) → IP-Adapter(A) → IP-Adapter(B) → Inpaint(C) → Regional(E)
"""


def simulate_pipeline_steps(
    b_color: str,
    has_logo: bool,
    logo_pos: str,
    progress_bar,
    status_text,
) -> list[str]:
    """
    模拟生图步骤，返回日志列表
    用 time.sleep 制造真实管线运行的节奏感
    """
    steps = [
        ("Step 1/4", "🔍 SAM 自动分割 — 识别床品 A/B 面区域", 0.15),
        ("Step 2/4", f"🎨 生成 B 面颜色遮罩 (Mask) — 目标色: {b_color}", 0.30),
        ("Step 3/4", "🔒 ControlNet 锁定 A 面褶皱结构 + Depth 透视", 0.55),
        ("Step 4/4", "⚗️ IP-Adapter 特征融合 + Inpaint 图案迁移 → 合成输出", 0.85),
    ]
    if has_logo:
        steps.insert(
            3,
            (
                "Step 3.5",
                f"📍 Regional Prompter 注入 Logo @ {logo_pos} (Attention Mask)",
                0.70,
            ),
        )

    logs: list[str] = []
    ts = datetime.now().strftime("%H:%M:%S")

    for tag, desc, prog in steps:
        status_text.markdown(f"**{tag}** — {desc}")
        progress_bar.progress(prog)
        log_line = f"[{ts}] {tag} | {desc} ... OK"
        logs.append(log_line)
        time.sleep(0.6)

    progress_bar.progress(1.0)
    status_text.markdown("**✅ 渲染完成** — 全部节点执行成功")
    return logs


# ──────────────────────────────────────────────
# Session State 初始化
# ──────────────────────────────────────────────
if "render_triggered" not in st.session_state:
    st.session_state.render_triggered = False
if "pipeline_logs" not in st.session_state:
    st.session_state.pipeline_logs = []


# ──────────────────────────────────────────────
# 主界面
# ──────────────────────────────────────────────
inject_custom_css()

# ═══════════════ 左侧边栏：特征输入源 ═══════════════
with st.sidebar:
    st.markdown('<div class="sidebar-title">🎛️ 床品渲染参数配置</div>', unsafe_allow_html=True)

    st.markdown("##### 📎 参考图上传")
    img_a = st.file_uploader(
        "上传区 A — 工艺参考图 (打褶 / 刺绣)",
        type=["png", "jpg", "jpeg", "webp"],
        key="upload_a",
        help="IP-Adapter 结构权重分支：提取褶皱与刺绣工艺特征",
    )
    img_b = st.file_uploader(
        "上传区 B — 款式风格图",
        type=["png", "jpg", "jpeg", "webp"],
        key="upload_b",
        help="IP-Adapter 风格权重分支：迁移整体款式设计语言",
    )
    img_c = st.file_uploader(
        "上传区 C — 图案花型图",
        type=["png", "jpg", "jpeg", "webp"],
        key="upload_c",
        help="Inpainting 局部重绘：将花型图案迁移至床品表面",
    )
    img_d = st.file_uploader(
        "上传区 D — 底图 (Base 床品电商图)",
        type=["png", "jpg", "jpeg", "webp"],
        key="upload_d",
        help="ControlNet Canny/Depth：保持床品形态与透视不变",
    )

    st.divider()

    b_color = st.selectbox(
        "床品 B 面 (被套内侧) 颜色替换",
        options=list(B_SIDE_COLOR_MAP.keys()),
        index=0,
        help="通过 SAM 分割 + 颜色 Mask 实现 B 面定向换色",
    )

    with st.expander("⚙️ 高级设置", expanded=False):
        st.markdown("##### 特殊印花 / Logo 指定渲染")
        img_e = st.file_uploader(
            "上传区 E — 特殊印花 / Logo 图",
            type=["png", "jpg", "jpeg", "webp"],
            key="upload_e",
            help="Regional Prompter + Attention Mask 单次生成锁定坐标",
        )
        logo_pos = st.selectbox(
            "印花指定位置",
            options=list(LOGO_POSITION_MAP.keys()),
            index=0,
        )

    st.divider()

    launch = st.button("🚀 启动定向渲染引擎", type="primary", use_container_width=True)


# ═══════════════ 右侧主内容区 ═══════════════
st.title("⚛️ SD 混合渲染流水线")
st.caption("ComfyUI Workflow 模拟 · Stable Diffusion + ControlNet + IP-Adapter + Inpainting")

# 解析上传元信息
meta_a = save_upload_preview(img_a, "A")
meta_b = save_upload_preview(img_b, "B")
meta_c = save_upload_preview(img_c, "C")
meta_d = save_upload_preview(img_d, "D")
meta_e = save_upload_preview(img_e, "E")
has_logo = meta_e is not None

# ── 启动按钮逻辑 ──
if launch:
    if meta_d is None:
        st.error("请先上传 **底图 (Image D)** — ControlNet 需要 Base 床品图作为形态锚点。")
    else:
        st.session_state.render_triggered = True
        st.session_state.pipeline_logs = []

if st.session_state.render_triggered and meta_d is not None:
    # ── 顶部状态指标 ──
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Checkpoint", "SDXL Base 1.0")
    c2.metric("ControlNet", "Canny + Depth")
    c3.metric("IP-Adapter", "Dual Branch")
    c4.metric("B 面换色", b_color)

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "⚙️ Prompt 与模型管线",
        "🧠 图像掩码与生图步骤",
        "🖼️ 最终渲染结果",
    ])

    # ══════ Tab 1：Prompt + 模型管线代码块 ══════
    with tab1:
        st.subheader("自动生成的系统级 Prompt")
        fabric_hint = "premium cotton sateen with fine pleated texture"
        positive = build_positive_prompt(fabric_hint, b_color, has_logo, logo_pos)
        regional = build_regional_prompts(b_color, logo_pos, has_logo)

        prompt_block = PROMPT_TEMPLATE.format(
            positive_prompt=positive,
            negative_prompt=NEGATIVE_BASE,
            regional_prompts=regional,
        )
        st.code(prompt_block, language="markdown")

        st.subheader("模型串联逻辑 (ComfyUI Node Graph)")
        st.markdown(
            """
            | 输入图 | SD 子模块 | 权重 / 参数 | 作用 |
            |--------|-----------|-------------|------|
            | **Image A** 工艺参考 | `IP-Adapter` (结构权重) | weight=0.85 | 迁移打褶/刺绣工艺细节 |
            | **Image B** 款式风格 | `IP-Adapter` (风格权重) | weight=0.65 | 迁移色调与设计语言 |
            | **Image C** 图案花型 | `Inpainting` (局部重绘) | denoise=0.55 | 花型图案定向迁移 |
            | **Image D** 底图 Base | `ControlNet` (Canny+Depth) | strength=0.72 | 锁定床品外轮廓与透视 |
            | **Image E** Logo 印花 | `Regional Prompter` | Attention Mask | 指定坐标单次注入 |
            """
        )

        pipeline_code = build_model_pipeline_code(
            meta_a, meta_b, meta_c, meta_d, meta_e, b_color, logo_pos
        )
        st.code(pipeline_code, language="python")

        # 上传文件信息摘要
        st.subheader("输入资源清单")
        uploads = [
            ("Image A (工艺)", meta_a),
            ("Image B (风格)", meta_b),
            ("Image C (花型)", meta_c),
            ("Image D (底图)", meta_d),
            ("Image E (Logo)", meta_e),
        ]
        for label, meta in uploads:
            if meta:
                st.success(f"{label}: `{meta['name']}` — {meta['width']}×{meta['height']}px, {meta['size_kb']} KB")
            else:
                st.warning(f"{label}: 未上传")

    # ══════ Tab 2：掩码步骤 + 进度模拟 ══════
    with tab2:
        st.subheader("图像掩码与分步生图流程")

        # 步骤说明卡片
        step_cards = [
            ("1. 自动分割识别床品 B 面",
             "使用 SAM (Segment Anything Model) 对 Image D 底图进行语义分割，"
             "分离被套外侧 (A面) 与内侧 (B面) 区域，输出 segment mask。"),
            ("2. 生成 B 面颜色遮罩 (Mask)",
             f"基于 SAM 分割结果，对 B 面区域生成颜色替换 Mask。"
             f"目标色: **{b_color}** → 通过 Latent 空间 inpaint 实现定向换色，不影响 A 面褶皱。"),
            ("3. ControlNet 锁定 A 面褶皱",
             "Image D 经 Canny 边缘检测 + MiDaS 深度估计，生成双重 Control Map，"
             "在 denoise 全程约束床品形态，防止 IP-Adapter 迁移时结构漂移。"),
            ("4. 多源特征融合生成",
             "IP-Adapter(A) 结构 + IP-Adapter(B) 风格 + Inpaint(C) 花型 "
             "在 KSampler 中按权重叠加，单次前向完成融合输出。"),
        ]
        for title, desc in step_cards:
            st.markdown(
                f'<div class="step-card"><h4>{title}</h4><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )

        if has_logo:
            bbox = LOGO_POSITION_MAP[logo_pos]["bbox"]
            st.info(
                f"**参考图 E 指定位置渲染逻辑**\n\n"
                f"采用 **Regional Prompter (区域提示词)** 结合 **Attention Mask (注意力遮罩)**，"
                f"在单次 KSampler 前向中将 Logo 特征约束到 `{logo_pos}` 区域。\n\n"
                f"- 坐标 bbox: `{bbox}` (归一化 0~1)\n"
                f"- mask_mode: `attention_soft` — 软注意力边界避免硬切痕迹\n"
                f"- 与全局 Prompt 并行注入，无需二次 Inpaint"
            )

        st.divider()
        st.subheader("管线运行日志 (实时模拟)")

        progress_bar = st.progress(0)
        status_text = st.empty()

        if not st.session_state.pipeline_logs:
            logs = simulate_pipeline_steps(b_color, has_logo, logo_pos, progress_bar, status_text)
            st.session_state.pipeline_logs = logs
        else:
            progress_bar.progress(1.0)
            status_text.markdown("**✅ 渲染完成** — 全部节点执行成功")

        log_output = "\n".join(st.session_state.pipeline_logs)
        st.markdown(f'<div class="pipeline-log">{log_output}</div>', unsafe_allow_html=True)

    # ══════ Tab 3：Mock 渲染结果对比（基于底图 PIL 结构性示意） ══════
    with tab3:
        st.subheader("渲染结果对比")

        st.warning(
            "⚠️ 架构说明：当前页面为前端交互与核心生图管线（Pipeline）逻辑演示。"
            "为保证网页秒开，未挂载真实的 ComfyUI GPU 推理集群。"
            "下方的渲染结果仅为基于基础 OpenCV/PIL 滤镜的结构性示意。"
            "在实际生产环境中，此处将通过 WebSocket 实时接收云端 SD 模型的渲染切片。"
        )

        # 从底图 D 加载原图，PIL 处理后作为 Mock 渲染结果
        base_img = load_uploaded_image(img_d)
        pattern_img = load_uploaded_image(img_c)
        logo_img = load_uploaded_image(img_e)
        mock_rendered = generate_mock_render(
            base_img,
            b_color=b_color,
            pattern_img=pattern_img,
            logo_img=logo_img,
            logo_pos=logo_pos,
        )

        col_orig, col_arrow, col_result = st.columns([5, 1, 5])

        with col_orig:
            st.markdown("**原图 (Image D — Base 底图)**")
            st.image(base_img, use_container_width=True)

        with col_arrow:
            st.markdown("&nbsp;", unsafe_allow_html=True)
            st.markdown("### →")

        with col_result:
            st.markdown("**渲染结果 (Pipeline Output — PIL 结构性示意)**")
            st.image(mock_rendered, use_container_width=True)
            st.caption("基于底图 D 经 PIL 滤镜处理生成，结构与原图保持一致")

        st.divider()

        # 参数回显
        st.markdown("##### 本次渲染参数快照")
        params = {
            "底图 (D)": meta_d["name"] if meta_d else "—",
            "工艺参考 (A)": meta_a["name"] if meta_a else "—",
            "风格参考 (B)": meta_b["name"] if meta_b else "—",
            "花型参考 (C)": meta_c["name"] if meta_c else "—",
            "B 面换色": b_color,
            "Logo 位置": logo_pos if has_logo else "—",
        }
        st.json(params)

        # B 面 Mask 预览（由底图 D 实时生成）
        st.markdown("##### B 面 SAM 分割 Mask 预览")
        mask_col1, mask_col2 = st.columns(2)
        with mask_col1:
            mask_preview = generate_mask_preview(base_img, b_color)
            st.image(mask_preview, caption="SAM 分割区域 × B 面目标色示意", use_container_width=True)
        with mask_col2:
            if b_color != "不替换":
                color_hex = B_SIDE_COLOR_MAP[b_color]
                st.markdown(
                    f'<div style="background:{color_hex};height:200px;border-radius:8px;'
                    f'display:flex;align-items:center;justify-content:center;'
                    f'font-weight:700;color:#333;">B 面目标色: {b_color}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("当前未启用 B 面换色，Mask 区域以红色高亮示意分割范围。")

else:
    # 未启动时的引导页
    st.info("👈 请在左侧边栏上传参考图并配置参数，然后点击 **🚀 启动定向渲染引擎**")

    st.markdown("### 系统架构概览")
    st.markdown(
        """
        ```
        ┌─────────────┐   ┌──────────────┐   ┌───────────────┐
        │  Image A    │──►│ IP-Adapter   │   │ 结构权重 0.85 │
        │  工艺参考    │   │  (CLIP-ViT)  │   │ 打褶/刺绣     │
        └─────────────┘   └──────┬───────┘   └───────────────┘
        ┌─────────────┐   ┌──────┴───────┐   ┌───────────────┐
        │  Image B    │──►│ IP-Adapter   │   │ 风格权重 0.65 │
        │  款式风格    │   │  (Style)     │   │ 色调/设计     │
        └─────────────┘   └──────┬───────┘   └───────────────┘
        ┌─────────────┐   ┌──────┴───────┐   ┌───────────────┐
        │  Image C    │──►│  Inpainting  │   │ denoise=0.55  │
        │  图案花型    │   │  (VAE Mask)  │   │ 花型局部迁移   │
        └─────────────┘   └──────┬───────┘   └───────────────┘
        ┌─────────────┐   ┌──────┴───────┐   ┌───────────────┐
        │  Image D    │──►│  ControlNet  │   │ Canny+Depth   │
        │  底图 Base   │   │  (Structure) │   │ 形态锁定      │
        └─────────────┘   └──────┬───────┘   └───────────────┘
                                   │
                            ┌──────▼───────┐
                            │   KSampler   │──► 最终渲染图
                            │  30步 / CFG7.5│
                            └──────────────┘
        ```
        """
    )

    st.markdown("### 核心技术栈")
    tech_cols = st.columns(4)
    tech_cols[0].markdown("**Stable Diffusion XL**\n\nBase Checkpoint + VAE")
    tech_cols[1].markdown("**ControlNet**\n\nCanny + Depth 双重约束")
    tech_cols[2].markdown("**IP-Adapter**\n\n双分支结构/风格迁移")
    tech_cols[3].markdown("**Inpainting + SAM**\n\n局部重绘 + 语义分割")
