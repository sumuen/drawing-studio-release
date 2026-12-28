"""Verified public model catalog, workflow missing-model resolver, and source URL parser."""
from __future__ import annotations

import re
from pathlib import PurePosixPath
from urllib.parse import parse_qs, unquote, urlsplit

from .drive import KINDS, MODEL_EXT
from .workflows import SEEDVR2_MODELS

DEFAULT_HF_ENDPOINT = 'https://huggingface.co'
HF_MIRROR_ENDPOINT = 'https://hf-mirror.com'


def normalize_hf_endpoint(endpoint: str | None = None, *, use_mirror: bool = False) -> str:
    if use_mirror:
        return HF_MIRROR_ENDPOINT
    raw = str(endpoint or '').strip().rstrip('/')
    if not raw:
        return DEFAULT_HF_ENDPOINT
    if raw not in {DEFAULT_HF_ENDPOINT, HF_MIRROR_ENDPOINT}:
        raise ValueError('hf_endpoint 仅支持 https://huggingface.co 或 https://hf-mirror.com')
    return raw


def hf_resolve_url(
    repo_id: str,
    repo_path: str,
    *,
    revision: str = 'main',
    hf_endpoint: str | None = None,
    use_mirror: bool = False,
) -> str:
    ep = normalize_hf_endpoint(hf_endpoint, use_mirror=use_mirror)
    rev = str(revision or 'main').strip() or 'main'
    rel = str(repo_path or '').lstrip('/')
    return f'{ep}/{repo_id}/resolve/{rev}/{rel}'


def _entry(
    ident: str,
    name: str,
    filename: str,
    kind: str,
    category: str,
    family: str,
    *,
    repo_id: str = '',
    repo_path: str = '',
    revision: str = 'main',
    url: str = '',
    source_type: str = 'huggingface',
    approx_gb: float = 0.0,
    sha256: str = '',
    requires_token: bool = False,
    recommended: bool = False,
    notes: str = '',
    tags: list[str] | None = None,
) -> dict:
    final_url = url or (hf_resolve_url(repo_id, repo_path or filename, revision=revision) if repo_id else '')
    return {
        'id': ident,
        'name': name,
        'filename': filename,
        'kind': kind,
        'category': category,
        'family': family,
        'source_type': source_type,
        'repo_id': repo_id,
        'repo_path': repo_path or filename,
        'revision': revision,
        'url': final_url,
        'approx_gb': approx_gb,
        'sha256': sha256,
        'requires_token': requires_token,
        'recommended': recommended,
        'notes': notes,
        'tags': list(tags or []),
    }


def _build_catalog_models() -> list[dict]:
    items = [
        # --- Image: MOSS ---
        _entry(
            'moss-image-sft-int8',
            'MOSS Image SFT (INT8 ConvRot)',
            'moss_image_sft_int8_convrot.safetensors',
            'diffusion_models',
            'image',
            'MOSS',
            repo_id='Comfy-Org/MOSS-Image',
            repo_path='diffusion_models/moss_image_sft_int8_convrot.safetensors',
            approx_gb=5.04,
            recommended=True,
            notes='MOSS 默认主力底模（L4 24GB 友好，需搭配 qwen3.5_9b_int8_convrot 与 flux2-vae）',
            tags=['moss', 'sft', 'l4'],
        ),
        _entry(
            'moss-image-base-bf16',
            'MOSS Image Base (BF16)',
            'moss_image_base_bf16.safetensors',
            'diffusion_models',
            'image',
            'MOSS',
            repo_id='Comfy-Org/MOSS-Image',
            repo_path='diffusion_models/moss_image_base_bf16.safetensors',
            approx_gb=11.2,
            notes='MOSS 基础原精底模（适配 Krea-2 + MOSS 双阶与 Civitai MOSS 画风 LoRA）',
            tags=['moss', 'base', 'bf16'],
        ),
        _entry(
            'qwen3.5-9b-int8-convrot',
            'Qwen3.5-9B Text Encoder (INT8 ConvRot)',
            'qwen3.5_9b_int8_convrot.safetensors',
            'text_encoders',
            'image',
            'MOSS',
            repo_id='Comfy-Org/MOSS-Image',
            repo_path='text_encoders/qwen3.5_9b_int8_convrot.safetensors',
            approx_gb=9.08,
            recommended=True,
            notes='MOSS Image 必需文本编码器',
            tags=['moss', 'text_encoder'],
        ),
        _entry(
            'flux2-vae',
            'FLUX.2 / MOSS VAE',
            'flux2-vae.safetensors',
            'vae',
            'image',
            'MOSS',
            repo_id='Comfy-Org/MOSS-Image',
            repo_path='vae/flux2-vae.safetensors',
            approx_gb=0.31,
            recommended=True,
            notes='MOSS Image 必需 VAE',
            tags=['moss', 'vae'],
        ),

        # --- Image: Anima & AnimaYume ---
        _entry(
            'anima-base-v1.0',
            'Anima Base v1.0',
            'anima-base-v1.0.safetensors',
            'diffusion_models',
            'image',
            'Anima',
            repo_id='circlestone-labs/Anima',
            repo_path='split_files/diffusion_models/anima-base-v1.0.safetensors',
            approx_gb=4.1,
            notes='Anima Base 轻量动漫文生图底模',
            tags=['anima', 'anime'],
        ),
        _entry(
            'animayume-v05',
            'AnimaYume Tuned v0.5',
            'animayume_v05.safetensors',
            'diffusion_models',
            'image',
            'Anima',
            repo_id='duongve/AnimaYume',
            repo_path='split_files/diffusion_models/AnimaYume_tuned_v05.safetensors',
            approx_gb=4.1,
            recommended=True,
            notes='AnimaYume v0.5 微调动漫底模（适配崩铁画风工作流）',
            tags=['anima', 'animayume'],
        ),
        _entry(
            'qwen-3-06b-base',
            'Qwen3-0.6B Text Encoder (Anima)',
            'qwen_3_06b_base.safetensors',
            'text_encoders',
            'image',
            'Anima',
            repo_id='circlestone-labs/Anima',
            repo_path='split_files/text_encoders/qwen_3_06b_base.safetensors',
            approx_gb=1.2,
            recommended=True,
            notes='Anima / AnimaYume 必需轻量文本编码器',
            tags=['anima', 'text_encoder'],
        ),
        _entry(
            'qwen-image-vae',
            'Qwen Image VAE',
            'qwen_image_vae.safetensors',
            'vae',
            'image',
            'Anima',
            repo_id='circlestone-labs/Anima',
            repo_path='split_files/vae/qwen_image_vae.safetensors',
            approx_gb=0.25,
            recommended=True,
            notes='Anima / Krea-2 共用 VAE',
            tags=['anima', 'krea2', 'vae'],
        ),

        # --- Image: Krea-2 & Illustrious SDXL ---
        _entry(
            'krea2-turbo-fp8',
            'Krea-2 Turbo FP8',
            'krea2_turbo_fp8.safetensors',
            'diffusion_models',
            'image',
            'Krea-2',
            repo_id='Comfy-Org/Krea-2',
            repo_path='diffusion_models/krea2_turbo_fp8.safetensors',
            approx_gb=11.8,
            notes='Krea-2 + MOSS 双阶工作流一阶构图底模',
            tags=['krea2', 'fp8'],
        ),
        _entry(
            'qwen3vl-4b-fp8-scaled',
            'Qwen3-VL 4B FP8 Scaled Encoder',
            'qwen3vl_4b_fp8_scaled.safetensors',
            'text_encoders',
            'image',
            'Krea-2',
            repo_id='DanielMarius/dms-qwen3vl-4b-fp8-scaled',
            repo_path='qwen3vl_4b_fp8_scaled.safetensors',
            approx_gb=4.8,
            notes='Krea-2 一阶文本编码器',
            tags=['krea2', 'text_encoder'],
        ),
        _entry(
            'wai-illustrious-sdxl-v17',
            'WAI Illustrious SDXL v17',
            'wai_illustrious_sdxl_v17.safetensors',
            'checkpoints',
            'image',
            'Illustrious',
            repo_id='LyliaEngine/waiIllustriousSDXL_v170',
            repo_path='waiIllustriousSDXL_v170.safetensors',
            approx_gb=6.46,
            notes='SDXL Illustrious 通用二次元融合 Checkpoint',
            tags=['sdxl', 'illustrious', 'checkpoint'],
        ),

        # --- Image: Public Civitai Style LoRAs ---
        _entry(
            'lora-moss-oblivion-cgi',
            'MOSS Oblivion CGI Style LoRA',
            'moss_oblivion_cgi.safetensors',
            'loras',
            'image',
            'MOSS LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3415950',
            approx_gb=0.14,
            notes='Civitai 公开 MOSS 画风 LoRA（部分节点需填写 Civitai Token 加速直连）',
            tags=['moss', 'lora', 'civitai'],
        ),
        _entry(
            'lora-moss-3d-character',
            'MOSS 3D Character Render LoRA',
            'moss_3d_character_render.safetensors',
            'loras',
            'image',
            'MOSS LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3426609',
            approx_gb=0.14,
            notes='Civitai 3D 角色渲染 LoRA',
            tags=['moss', 'lora', 'civitai'],
        ),
        _entry(
            'lora-moss-wangzhe-25d',
            'MOSS Wangzhe 2.5D Style LoRA',
            'moss_wangzhe_25d.safetensors',
            'loras',
            'image',
            'MOSS LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3430983',
            approx_gb=0.14,
            notes='Civitai 2.5D 半厚涂国风 LoRA',
            tags=['moss', 'lora', 'civitai'],
        ),
        _entry(
            'lora-moss-hsr-evernight',
            'MOSS HSR Evernight Style LoRA',
            'moss_hsr_evernight.safetensors',
            'loras',
            'image',
            'MOSS LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3433283',
            approx_gb=0.14,
            notes='Civitai MOSS 长夜画风 LoRA',
            tags=['moss', 'lora', 'hsr', 'civitai'],
        ),
        _entry(
            'lora-moss-hsr-silver-wolf',
            'MOSS HSR Silver Wolf Style LoRA',
            'moss_hsr_silver_wolf.safetensors',
            'loras',
            'image',
            'MOSS LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3436193',
            approx_gb=0.14,
            notes='Civitai MOSS 银狼画风 LoRA',
            tags=['moss', 'lora', 'hsr', 'civitai'],
        ),
        _entry(
            'lora-moss-blender3d-v2',
            'MOSS Blender 3D v2 LoRA',
            'moss_blender3d_v2.safetensors',
            'loras',
            'image',
            'MOSS LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3441491',
            approx_gb=0.14,
            notes='Civitai MOSS Blender 3D v2 画风 LoRA',
            tags=['moss', 'lora', 'civitai'],
        ),
        _entry(
            'lora-illustrious-hsr-official',
            'Illustrious HSR Official Art LoRA',
            'illustrious_hsr_official_art.safetensors',
            'loras',
            'image',
            'Illustrious LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/1852115',
            approx_gb=0.22,
            notes='Illustrious 崩铁官方立绘风 LoRA',
            tags=['illustrious', 'lora', 'civitai'],
        ),
        _entry(
            'lora-anima-hsr-cg',
            'Anima HSR CG Style LoRA',
            'anima_hsr_cg.safetensors',
            'loras',
            'image',
            'Anima LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3066017',
            approx_gb=0.15,
            notes='Anima 崩铁 CG 画风 LoRA',
            tags=['anima', 'lora', 'civitai'],
        ),
        _entry(
            'lora-anima-hsr-3d',
            'Anima HSR 3D Style LoRA',
            'anima_hsr_3d.safetensors',
            'loras',
            'image',
            'Anima LoRA',
            source_type='civitai',
            url='https://civitai.com/api/download/models/3069004',
            approx_gb=0.15,
            notes='Anima 崩铁 3D 画风 LoRA',
            tags=['anima', 'lora', 'civitai'],
        ),

        # --- Video: MiniMax H3 + Turbo LoRAs + Upscaler + RIFE ---
        _entry(
            'minimax-h3-fl2va-int8',
            'MiniMax H3 FL2VA (INT8 ConvRot)',
            'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
            'diffusion_models',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors',
            approx_gb=20.0,
            recommended=True,
            notes='首尾帧/续写视频音画底模 INT8 剪枝版（24G/40G/96G 友好）',
            tags=['h3', 'video', 'int8'],
        ),
        _entry(
            'minimax-h3-ref2va-int8',
            'MiniMax H3 REF2VA (INT8 ConvRot)',
            'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
            'diffusion_models',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors',
            approx_gb=20.0,
            recommended=True,
            notes='参考图驱动音画底模 INT8 剪枝版',
            tags=['h3', 'video', 'int8'],
        ),
        _entry(
            'minimax-h3-fl2va-bf16',
            'MiniMax H3 FL2VA (BF16 满血版)',
            'minimax_h3_fl2va_bf16.safetensors',
            'diffusion_models',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='diffusion_models/minimax_h3_fl2va_bf16.safetensors',
            approx_gb=66.0,
            notes='首尾帧/续写音画全量 BF16 底模（建议 G4 96GB 使用）',
            tags=['h3', 'video', 'bf16'],
        ),
        _entry(
            'minimax-h3-ref2va-bf16',
            'MiniMax H3 REF2VA (BF16 满血版)',
            'minimax_h3_ref2va_bf16.safetensors',
            'diffusion_models',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='diffusion_models/minimax_h3_ref2va_bf16.safetensors',
            approx_gb=66.0,
            notes='参考图驱动音画全量 BF16 底模（建议 G4 96GB 使用）',
            tags=['h3', 'video', 'bf16'],
        ),
        _entry(
            'qwen3vl-32b-minimax-h3-awq',
            'Qwen3-VL 32B MiniMax H3 Text Encoder (NVFP4 AWQ)',
            'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
            'text_encoders',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
            approx_gb=19.0,
            recommended=True,
            notes='MiniMax H3 全系列必需多模态文本编码器',
            tags=['h3', 'video', 'text_encoder'],
        ),
        _entry(
            'minimax-h3-audio-vae',
            'MiniMax H3 Audio VAE (FP32)',
            'minimax_h3_audio_vae_fp32.safetensors',
            'vae',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='vae/minimax_h3_audio_vae_fp32.safetensors',
            approx_gb=0.6,
            recommended=True,
            notes='MiniMax H3 音轨解码 VAE',
            tags=['h3', 'video', 'vae'],
        ),
        _entry(
            'minimax-h3-video-vae-fp16',
            'MiniMax H3 Video VAE (FP16)',
            'minimax_h3_video_vae_fp16.safetensors',
            'vae',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='vae/minimax_h3_video_vae_fp16.safetensors',
            approx_gb=1.0,
            recommended=True,
            notes='MiniMax H3 官方原精视频 VAE',
            tags=['h3', 'video', 'vae'],
        ),
        _entry(
            'minimax-h3-video-vae-int8',
            'MiniMax H3 Video VAE (INT8 ConvRot)',
            'minimax_h3_video_vae_int8_convrot.safetensors',
            'vae',
            'video',
            'MiniMax H3',
            repo_id='Comfy-Org/MiniMax-H3',
            repo_path='vae/minimax_h3_video_vae_int8_convrot.safetensors',
            approx_gb=0.5,
            notes='MiniMax H3 省显存视频 VAE（可替换无缝版 VAE）',
            tags=['h3', 'video', 'vae'],
        ),
        _entry(
            'minimax-h3-crispvae-int8',
            'MiniMax H3 CrispVAE (INT8 ConvRot-256 锐利提速版)',
            'minimax_h3_crispvae_enc_int8_convrot.safetensors',
            'vae',
            'video',
            'MiniMax H3',
            repo_id='indhic-ai/MiniMax-H3-CrispVAE',
            repo_path='minimax_h3_crispvae_enc_int8_convrot.safetensors',
            approx_gb=2.4,
            recommended=True,
            notes='MiniMax H3 锐利提速视频 VAE（内置官方编码器 + CrispVAE 解码器，解码提速 ~4× 且细节更锐利，需 ComfyUI-H3-CrispVAE 节点）',
            tags=['h3', 'video', 'vae', 'crispvae'],
        ),
        _entry(
            'minimax-h3-fl2v-turbo-v12',
            'MiniMax H3 FL2V 8-Step Turbo v1.2 LoRA',
            'minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors',
            'loras',
            'video',
            'MiniMax H3',
            repo_id='lightx2v/Minimax-h3-Turbo',
            repo_path='minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors',
            approx_gb=0.7,
            recommended=True,
            notes='首尾帧/续写 8 步加速 Turbo LoRA',
            tags=['h3', 'video', 'lora'],
        ),
        _entry(
            'minimax-h3-ref2v-turbo-v11',
            'MiniMax H3 REF2V 8-Step Turbo v1.1 LoRA',
            'minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors',
            'loras',
            'video',
            'MiniMax H3',
            repo_id='lightx2v/Minimax-h3-Turbo',
            repo_path='minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors',
            approx_gb=0.7,
            recommended=True,
            notes='参考图视频 8 步加速 Turbo LoRA',
            tags=['h3', 'video', 'lora'],
        ),
        _entry(
            'minimax-h3-latent-upscaler',
            'MiniMax H3 3D Conv Latent Upscaler v1',
            'minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors',
            'latent_upscale_models',
            'video',
            'MiniMax H3',
            repo_id='LBH-123-AI/Minimax_h3_latent_Upscaler',
            repo_path='minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors',
            approx_gb=0.35,
            notes='H3 一致性精修 1.2× 潜空间放大权重',
            tags=['h3', 'video', 'upscale'],
        ),
        _entry(
            'rife49',
            'RIFE 4.9 视频补帧模型',
            'rife49.pth',
            'vfi_models',
            'video',
            'Frame Interpolation',
            source_type='github',
            url='https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife49.pth',
            approx_gb=0.04,
            recommended=True,
            notes='24fps 电影感/高帧率视频补帧模型',
            tags=['rife', 'video', 'vfi'],
        ),

        # --- LLM: Qwen4 NInfer (L4 & G4), Essay Humanizer v2.0, Qwen3.8-27B ---
        _entry(
            'qwen4-heretic-v2-iq4xs-ninfer',
            'Qwen4-35B-A3B Heretic V2 IQ4_XS (L4 NInfer 主模型)',
            'Qwen4-35B-A3B-Heretic-V2-UD-IQ4_XS-MTP1207-Q5_K-DFlash2-Q8_0-Vision.ninfer',
            'llm',
            'llm',
            'Qwen4 NInfer',
            repo_id='SPK1337/Qwen4-35B-A3B-Uncensored-Unsloth-NInfer-v3',
            repo_path='Qwen4-35B-A3B-Heretic-V2-UD-IQ4_XS-MTP1207-Q5_K-DFlash2-Q8_0-Vision.ninfer',
            approx_gb=21.96,
            sha256='93d0d106209dfe75c1b66d57847b02f89b969dfadfc3c12b2d531ff5a60b9f76',
            recommended=True,
            notes='L4 256K 性价比方案主力权重（MTP1207 Q5_K + Vision + DFlash2 Q8_0），实测 ~147 tok/s',
            tags=['llm', 'qwen4', 'ninfer', 'l4'],
        ),
        _entry(
            'qwen4-engram-iq4nl-ninfer',
            'Qwen4 Engram IQ4_NL (L4 NInfer RAM 词表)',
            'Qwen4-Engram-IQ4_NL.ninfer',
            'llm',
            'llm',
            'Qwen4 NInfer',
            repo_id='SPK1337/Qwen4-35B-A3B-Uncensored-Unsloth-NInfer-v3',
            repo_path='Qwen4-Engram-IQ4_NL.ninfer',
            approx_gb=11.52,
            sha256='a1cdbf066b838fa3c9a83f2687ecac22bb14d3c242590c29616a804a15ee8aaf',
            recommended=True,
            notes='L4 NInfer 配套共享 Engram n-gram 词表（全常驻 52G RAM，必需搭档）',
            tags=['llm', 'qwen4', 'ninfer', 'engram'],
        ),
        _entry(
            'qwen4-heretic-v2-iq3s-ninfer',
            'Qwen4-35B-A3B Heretic V2 IQ3_S (L4 省内存版)',
            'Qwen4-Heretic-V2-IQ3_S-Vision-MTP-DFlash2-Q8_0.ninfer',
            'llm',
            'llm',
            'Qwen4 NInfer',
            repo_id='SPK1337/Qwen4-35B-A3B-Uncensored-Unsloth-NInfer-v3',
            repo_path='Qwen4-Heretic-V2-IQ3_S-Vision-MTP-DFlash2-Q8_0.ninfer',
            approx_gb=19.73,
            sha256='05409521acb48237adb7788d15f10ea6cbb562fc26fcf7cb36b13cd2ff5db4a7',
            notes='L4 NInfer 内存极端受限兜底版',
            tags=['llm', 'qwen4', 'ninfer', 'l4'],
        ),
        _entry(
            'qwen4-g4-allowa4-nvfp4-ninfer',
            'Qwen4-35B-A3B Heretic NVFP4 AllowA4 (G4 96GB 满血版)',
            'qwen4_35b_a3b_heretic_allowA4.ninfer',
            'llm',
            'llm',
            'Qwen4 NInfer',
            repo_id='Gabt123/Qwen4-35B-A3B-Heretic-NVFP4-NInfer-V3',
            repo_path='qwen4_35b_a3b_heretic_allowA4.ninfer',
            revision='AllowA4',
            approx_gb=33.7,
            notes='G4 96GB Blackwell 512K × 12 并发满血权重，单路 ~432 tok/s',
            tags=['llm', 'qwen4', 'ninfer', 'g4'],
        ),
        _entry(
            'essay-humanizer-v2-4b-q8',
            'Essay Humanizer v2.0 · 4B GRPO Q8_0 (论文去 AI 味)',
            'Qwen3.5-4B-Base.Q8_0.gguf',
            'llm',
            'llm',
            'Essay Humanizer',
            repo_id='HiggsQi/essay-humanizer',
            repo_path='v2.0/qwen3.5-4b-base-gguf/Qwen3.5-4B-Base.Q8_0.gguf',
            approx_gb=4.61,
            recommended=True,
            notes='HiggsQi 开源 v2.0（52/52 人工判定，0/52 硬指标触发），仅 4.61 GB，T4/L4 秒起',
            tags=['llm', 'essay-humanizer', 'gguf', 't4'],
        ),
        _entry(
            'essay-humanizer-v2-9b-q4',
            'Essay Humanizer v2.0 · 9B GRPO Q4_K_M (深度去 AI 味)',
            'Qwen3.5-9B-Base.Q4_K_M.gguf',
            'llm',
            'llm',
            'Essay Humanizer',
            repo_id='HiggsQi/essay-humanizer',
            repo_path='v2.0/qwen3.5-9b-base-gguf/Qwen3.5-9B-Base.Q4_K_M.gguf',
            approx_gb=5.83,
            notes='HiggsQi 开源 v2.0 9B GRPO 版本，更强学术润色多样性',
            tags=['llm', 'essay-humanizer', 'gguf', 't4'],
        ),
        _entry(
            'huihui-qwen3.8-27b-ud-q4-k-xl',
            'Qwen3.8-27B 无审核 Huihui UD-Q4_K_XL',
            'Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf',
            'llm',
            'llm',
            'Qwen3.8 GGUF',
            repo_id='huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
            repo_path='Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf',
            approx_gb=16.2,
            notes='L4 24GB 通用无审核 Qwen3.8 GGUF',
            tags=['llm', 'qwen3.8', 'gguf'],
        ),
        _entry(
            'huihui-qwen3.8-27b-mmproj',
            'Qwen3.8-27B Vision mmproj (BF16)',
            'mmproj-model-bf16.gguf',
            'llm',
            'llm',
            'Qwen3.8 GGUF',
            repo_id='huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
            repo_path='mmproj-model-bf16.gguf',
            approx_gb=0.87,
            notes='Qwen3.8-27B GGUF 视觉多模态投影权重',
            tags=['llm', 'qwen3.8', 'mmproj'],
        ),
        _entry(
            'heretic-qwen3.8-27b-q4-k-m',
            'Qwen3.8-27B Heretic Q4_K_M',
            'Qwen3.8-27B-Heretic-Q4_K_M.gguf',
            'llm',
            'llm',
            'Qwen3.8 GGUF',
            repo_id='0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF',
            repo_path='Qwen3.8-27B-Heretic-Q4_K_M.gguf',
            approx_gb=15.4,
            notes='Heretic SVD 正交去拒绝 Qwen3.8 GGUF',
            tags=['llm', 'qwen3.8', 'gguf'],
        ),
    ]

    for s in SEEDVR2_MODELS:
        fn = s['filename']
        items.append(_entry(
            f"seedvr2-{fn.removesuffix('.safetensors')}",
            f"SeedVR2 {s['label']}",
            fn,
            'seedvr2',
            'video',
            'SeedVR2',
            repo_id=s['repo'],
            repo_path=fn,
            url=s['url'],
            approx_gb=float(s.get('approx_gb') or 0.0),
            sha256=str(s.get('sha256') or ''),
            recommended=bool(s.get('recommended')),
            notes=str(s.get('notes') or ''),
            tags=['seedvr2', 'upscale', 'video'],
        ))

    return items


CATALOG_MODELS: list[dict] = _build_catalog_models()
_BY_ID = {m['id']: m for m in CATALOG_MODELS}
_BY_FILENAME = {}
for _m in CATALOG_MODELS:
    _BY_FILENAME.setdefault(_m['filename'], _m)
    _BY_FILENAME.setdefault(PurePosixPath(_m['repo_path']).name, _m)

# Known community/optional substitutes for workflow resolver hints
_MANUAL_SUBSTITUTE_HINTS = {
    'minimax_h3_video_vae_dully_seamless_v1_int8convrot.safetensors': (
        '该无缝视频 VAE 属于第三方私有/社区权重；可先在模型下载目录下载官方「minimax_h3_video_vae_int8_convrot.safetensors」'
        '并在绘图/参数栏将 video_vae 切换为它，或手动粘贴镜像 URL 下载。'
    ),
    'MysticXXX_MMH3-V5-ref2va.safetensors': (
        '该 Mystic V5 REF2VA LoRA 为社区风格权重，请在「自定义下载」中粘贴其公开链接或手动上传至 Drive DrawingStudio/models/loras/。'
    ),
}

MODEL_PACKS = [
    {
        'id': 'moss-sft',
        'name': 'MOSS SFT 入门套装 (L4 推荐)',
        'category': 'image',
        'description': '包含 MOSS SFT INT8 底模 + Qwen3.5-9B 编码器 + FLUX.2 VAE，适合 24GB L4 快速出图。',
        'model_ids': ['moss-image-sft-int8', 'qwen3.5-9b-int8-convrot', 'flux2-vae'],
    },
    {
        'id': 'moss-base',
        'name': 'MOSS Base BF16 全精套装',
        'category': 'image',
        'description': 'MOSS Base BF16 底模 + Qwen3.5-9B + FLUX.2 VAE，适配全部 MOSS Civitai 画风 LoRA。',
        'model_ids': ['moss-image-base-bf16', 'qwen3.5-9b-int8-convrot', 'flux2-vae'],
    },
    {
        'id': 'anima-base',
        'name': 'Anima / AnimaYume 二次元套装',
        'category': 'image',
        'description': '轻量二次元工作流全套：Anima Base + AnimaYume v0.5 + Qwen3-0.6B + Qwen Image VAE。',
        'model_ids': ['anima-base-v1.0', 'animayume-v05', 'qwen-3-06b-base', 'qwen-image-vae'],
    },
    {
        'id': 'krea2-moss-dual',
        'name': 'Krea-2 + MOSS 双阶精绘套装',
        'category': 'image',
        'description': 'Krea-2 Turbo 一阶构图 + MOSS Base 二阶精绘完整依赖。',
        'model_ids': ['krea2-turbo-fp8', 'qwen3vl-4b-fp8-scaled', 'qwen-image-vae', 'moss-image-base-bf16', 'qwen3.5-9b-int8-convrot', 'flux2-vae'],
    },
    {
        'id': 'h3-int8',
        'name': 'MiniMax H3 INT8 音画视频套装',
        'category': 'video',
        'description': 'H3 FL2VA + REF2VA INT8 剪枝底模、Qwen3-VL 32B 编码器、音视频 VAE 与双 Turbo LoRA。',
        'model_ids': [
            'minimax-h3-fl2va-int8', 'minimax-h3-ref2va-int8', 'qwen3vl-32b-minimax-h3-awq',
            'minimax-h3-audio-vae', 'minimax-h3-crispvae-int8', 'minimax-h3-video-vae-int8', 'minimax-h3-video-vae-fp16',
            'minimax-h3-fl2v-turbo-v12', 'minimax-h3-ref2v-turbo-v11',
        ],
    },
    {
        'id': 'seedvr2-balanced',
        'name': 'SeedVR2 高清精修 + RIFE 补帧',
        'category': 'video',
        'description': 'SeedVR2 3B FP8 + 7B Sharp FP8 + EMA VAE + RIFE 4.9，覆盖图片放大与视频精修/补帧。',
        'model_ids': [
            'seedvr2-seedvr2_ema_3b_fp8_e4m3fn',
            'seedvr2-seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16',
            'seedvr2-ema_vae_fp16',
            'rife49',
        ],
    },
    {
        'id': 'qwen4-l4-ninfer',
        'name': 'Qwen4-35B-A3B L4 256K (NInfer 无审核)',
        'category': 'llm',
        'description': 'dsh 线上 L4 验证方案（2.73 CU/h，~147 tok/s）：Heretic V2 IQ4_XS + Engram IQ4_NL。',
        'model_ids': ['qwen4-heretic-v2-iq4xs-ninfer', 'qwen4-engram-iq4nl-ninfer'],
    },
    {
        'id': 'qwen4-g4-ninfer',
        'name': 'Qwen4-35B-A3B G4 96GB 512K 满血版',
        'category': 'llm',
        'description': 'dsh Blackwell G4 验证方案（~432 tok/s，12×512K）：AllowA4 NVFP4 NInfer 权重。',
        'model_ids': ['qwen4-g4-allowa4-nvfp4-ninfer'],
    },
    {
        'id': 'essay-humanizer-v2',
        'name': 'Essay Humanizer v2.0 去 AI 味套装',
        'category': 'llm',
        'description': 'HiggsQi 开源 v2.0（4B Q8_0 满贯 52/52 人工 + 9B Q4_K_M），8G/免费 T4 可离线跑。',
        'model_ids': ['essay-humanizer-v2-4b-q8', 'essay-humanizer-v2-9b-q4'],
    },
]
_PACK_MAP = {p['id']: p for p in MODEL_PACKS}


def lookup_catalog_model(key_or_filename: str) -> dict | None:
    key = str(key_or_filename or '').strip()
    if not key:
        return None
    if key in _BY_ID:
        return dict(_BY_ID[key])
    if key in _BY_FILENAME:
        return dict(_BY_FILENAME[key])
    base = PurePosixPath(key.replace('\\', '/')).name
    if base in _BY_FILENAME:
        return dict(_BY_FILENAME[base])
    return None


def get_pack(pack_id: str) -> dict | None:
    pack = _PACK_MAP.get(str(pack_id or '').strip())
    return dict(pack) if pack else None


def _installed_lookup(installed_models: list[dict] | None) -> dict[str, dict]:
    by_name = {}
    for row in installed_models or []:
        if not isinstance(row, dict):
            continue
        if not (row.get('drive_file_id') or row.get('file_id')):
            continue
        for k in ('filename', 'name', 'id'):
            val = str(row.get(k) or '').strip()
            if val:
                by_name.setdefault(val, row)
                by_name.setdefault(PurePosixPath(val.replace('\\', '/')).name, row)
    return by_name


def get_catalog(installed_models: list[dict] | None = None) -> dict:
    installed = _installed_lookup(installed_models)
    models = []
    for item in CATALOG_MODELS:
        match = installed.get(item['filename']) or installed.get(PurePosixPath(item['repo_path']).name)
        models.append({
            **item,
            'installed': bool(match),
            'drive_file_id': (match.get('drive_file_id') or match.get('file_id')) if match else None,
            'status': match.get('status') if match else 'not_installed',
        })
    installed_ids = {m['id'] for m in models if m['installed']}
    packs = []
    for p in MODEL_PACKS:
        pack_models = [_BY_ID[mid] for mid in p['model_ids'] if mid in _BY_ID]
        total_gb = round(sum(float(m.get('approx_gb') or 0) for m in pack_models), 2)
        missing_count = sum(1 for mid in p['model_ids'] if mid not in installed_ids)
        packs.append({
            **p,
            'total_gb': total_gb,
            'missing_count': missing_count,
            'installed_count': len(p['model_ids']) - missing_count,
        })
    return {'models': models, 'packs': packs}


_MODEL_INPUT_KIND_HINTS = {
    'ckpt_name': 'checkpoints',
    'unet_name': 'diffusion_models',
    'lora_name': 'loras',
    'clip_name': 'text_encoders',
    'clip_name1': 'text_encoders',
    'clip_name2': 'text_encoders',
    'vae_name': 'vae',
    'dit_model': 'seedvr2',
    'vae_model': 'seedvr2',
    'upscale_model': 'upscale_models',
    'model_name': 'latent_upscale_models',
}


def resolve_workflow_downloads(workflow_record: dict, installed_models: list[dict] | None = None) -> dict:
    installed = _installed_lookup(installed_models)
    wf = (workflow_record or {}).get('workflow') or (workflow_record or {}).get('prompt') or {}
    if not isinstance(wf, dict):
        return {'already_installed': [], 'downloadable': [], 'manual': []}

    seen_files: set[str] = set()
    already_installed: list[dict] = []
    downloadable: list[dict] = []
    manual: list[dict] = []

    nodes = wf.values() if 'nodes' not in wf else []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        ct = str(node.get('class_type') or '')
        inputs = node.get('inputs') or {}
        if not isinstance(inputs, dict):
            continue
        for key, val in inputs.items():
            if not isinstance(val, str):
                continue
            cleaned = val.strip().replace('\\', '/')
            if not cleaned:
                continue
            ext = PurePosixPath(cleaned).suffix.lower()
            if ext not in MODEL_EXT:
                continue
            base = PurePosixPath(cleaned).name
            if base in seen_files:
                continue
            seen_files.add(base)

            if base in installed or cleaned in installed:
                row = installed.get(base) or installed[cleaned]
                already_installed.append({
                    'filename': base,
                    'kind': row.get('kind') or 'other',
                    'drive_file_id': row.get('drive_file_id') or row.get('file_id'),
                })
                continue

            entry = lookup_catalog_model(base)
            if entry:
                downloadable.append(entry)
                continue

            suggested_kind = 'seedvr2' if 'SeedVR2' in ct else _MODEL_INPUT_KIND_HINTS.get(key, 'other')
            if suggested_kind not in KINDS:
                suggested_kind = 'other'
            manual.append({
                'filename': base,
                'kind': suggested_kind,
                'node_class': ct,
                'hint': _MANUAL_SUBSTITUTE_HINTS.get(
                    base,
                    f'官方目录暂未收录该第三方/自定义文件，可粘贴其直链至自定义下载，或手动上传至 DrawingStudio/models/{suggested_kind}/{base}',
                ),
            })

    return {
        'already_installed': already_installed,
        'downloadable': downloadable,
        'manual': manual,
    }


def _infer_kind_from_filename_or_path(path_str: str) -> str:
    low = str(path_str or '').lower()
    if low.endswith('.ninfer') or low.endswith('.gguf'):
        return 'llm'
    for kind in KINDS:
        if f'/{kind}/' in f'/{low}':
            return kind
    if 'lora' in low:
        return 'loras'
    if 'vae' in low:
        return 'vae'
    if 'text_encoder' in low or 'clip' in low or 'qwen' in low:
        return 'text_encoders'
    if 'seedvr2' in low:
        return 'seedvr2'
    if 'rife' in low:
        return 'vfi_models'
    if 'upscal' in low:
        return 'latent_upscale_models' if 'latent' in low else 'upscale_models'
    if 'diffusion_model' in low or 'unet' in low:
        return 'diffusion_models'
    return 'checkpoints'


def parse_model_source_url(url: str, *, hf_endpoint: str | None = None, use_mirror: bool = False) -> dict:
    raw = str(url or '').strip()
    if not raw:
        raise ValueError('下载链接不能为空')
    parts = urlsplit(raw)
    host = (parts.hostname or '').lower()

    # HuggingFace / hf-mirror blob or resolve URL: /<owner>/<repo>/(blob|resolve|raw)/<rev>/<path>
    if host in {'huggingface.co', 'hf-mirror.com', 'www.huggingface.co'}:
        m = re.match(r'^/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(?:blob|resolve|raw)/([^/]+)/(.+)$', parts.path)
        if not m:
            raise ValueError('Hugging Face 文件链接格式应为 https://huggingface.co/<owner>/<repo>/resolve|blob/<branch>/<path>')
        repo_id, revision, repo_path = m.group(1), unquote(m.group(2)), unquote(m.group(3))
        filename = PurePosixPath(repo_path).name
        target_ep = normalize_hf_endpoint(
            hf_endpoint or ('https://hf-mirror.com' if host == 'hf-mirror.com' else None),
            use_mirror=use_mirror,
        )
        return {
            'source_type': 'huggingface',
            'repo_id': repo_id,
            'repo_path': repo_path,
            'revision': revision,
            'filename': filename,
            'kind': _infer_kind_from_filename_or_path(repo_path),
            'url': hf_resolve_url(repo_id, repo_path, revision=revision, hf_endpoint=target_ep),
        }

    # Civitai model / download URL
    if host in {'civitai.com', 'www.civitai.com'}:
        dl_match = re.match(r'^/api/download/models/(\d+)$', parts.path)
        if dl_match:
            vid = dl_match.group(1)
            return {
                'source_type': 'civitai',
                'repo_id': '',
                'repo_path': '',
                'revision': '',
                'filename': f'civitai_model_{vid}.safetensors',
                'kind': 'loras',
                'url': f'https://civitai.com/api/download/models/{vid}',
            }
        qs = parse_qs(parts.query)
        vid_list = qs.get('modelVersionId') or []
        if vid_list and vid_list[0].isdigit():
            vid = vid_list[0]
            return {
                'source_type': 'civitai',
                'repo_id': '',
                'repo_path': '',
                'revision': '',
                'filename': f'civitai_model_{vid}.safetensors',
                'kind': 'loras',
                'url': f'https://civitai.com/api/download/models/{vid}',
            }
        raise ValueError('Civitai 链接请使用模型下载接口 https://civitai.com/api/download/models/<version_id> 或带 ?modelVersionId= 的页面链接')

    # Generic HTTPS/HTTP URL
    path_name = unquote(PurePosixPath(parts.path or '').name)
    return {
        'source_type': 'url',
        'repo_id': '',
        'repo_path': '',
        'revision': '',
        'filename': path_name,
        'kind': _infer_kind_from_filename_or_path(path_name),
        'url': raw,
    }
