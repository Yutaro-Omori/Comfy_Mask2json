import os
import json
import torch
import folder_paths


class VideoInfoExtractor:
    """ComfyUI標準の Load Video (VIDEO型) から FPS と解像度を自動抽出するノード"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
            }
        }

    RETURN_TYPES = ("VIDEO_META", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("video_meta", "fps", "width", "height")
    FUNCTION = "extract_info"
    CATEGORY = "mask/tracking"

    def extract_info(self, video):
        fps = 30.0
        width = 0
        height = 0

        # 解像度の取得
        if hasattr(video, "get_dimensions"):
            try:
                w, h = video.get_dimensions()
                width, height = int(w), int(h)
            except Exception:
                pass

        # FPS（および未取得なら解像度）の取得
        if hasattr(video, "get_components"):
            components = video.get_components()
            if hasattr(components, "frame_rate") and components.frame_rate is not None:
                fps = float(components.frame_rate)
            if (width == 0 or height == 0) and hasattr(components, "images") and components.images is not None:
                # images shape: (B, H, W, C)
                height = int(components.images.shape[1])
                width = int(components.images.shape[2])

        video_meta = {
            "fps": round(fps, 4),
            "width": width,
            "height": height,
        }

        print(f"[VideoInfoExtractor] fps={video_meta['fps']}, width={width}, height={height}")
        return (video_meta, video_meta["fps"], width, height)


class MaskCentroidAreaToJSON:
    """マスクバッチから重心と面積を算出しJSON保存するノード（video_meta対応版）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "filename_prefix": ("STRING", {"default": "head_track"}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "video_meta": ("VIDEO_META",),
                "fps": ("FLOAT", {"default": 30.0, "min": 0.01, "max": 240.0, "step": 0.01}),
                "orig_width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1}),
                "orig_height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1}),
                "scale_by": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 4.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("json_path",)
    FUNCTION = "export_json"
    OUTPUT_NODE = True
    CATEGORY = "mask/tracking"

    def export_json(
        self,
        mask,
        filename_prefix,
        threshold,
        video_meta=None,
        fps=30.0,
        orig_width=0,
        orig_height=0,
        scale_by=1.0,
    ):
        # video_meta が接続されていれば自動で最優先採用
        if video_meta is not None:
            fps = float(video_meta.get("fps", fps))
            orig_width = int(video_meta.get("width", orig_width))
            orig_height = int(video_meta.get("height", orig_height))

        # マスクの形状を (B, H, W) に統一
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        total_frames, mask_h, mask_w = mask.shape

        # 元解像度へ戻すための倍率を決定
        if orig_width > 0 and orig_height > 0:
            scale_x = orig_width / float(mask_w)
            scale_y = orig_height / float(mask_h)
            out_width = orig_width
            out_height = orig_height
            actual_scale = round(mask_w / float(orig_width), 4)
        else:
            scale_x = 1.0 / float(scale_by)
            scale_y = 1.0 / float(scale_by)
            out_width = int(round(mask_w * scale_x))
            out_height = int(round(mask_h * scale_y))
            actual_scale = float(scale_by)

        frames_data = []

        for idx in range(total_frames):
            frame_mask = mask[idx] > threshold
            coords = torch.nonzero(frame_mask, as_tuple=False)  # shape: (N, 2) -> [y, x]
            area = int(coords.shape[0])

            if area == 0:
                frames_data.append({
                    "frame": idx,
                    "x": None,
                    "y": None,
                    "area": 0,
                })
            else:
                mean_y = coords[:, 0].float().mean().item()
                mean_x = coords[:, 1].float().mean().item()

                frames_data.append({
                    "frame": idx,
                    "x": round(mean_x * scale_x, 2),
                    "y": round(mean_y * scale_y, 2),
                    "area": area,
                })

        payload = {
            "meta": {
                "fps": round(float(fps), 4),
                "width": out_width,
                "height": out_height,
                "mask_width": int(mask_w),
                "mask_height": int(mask_h),
                "scale_by": actual_scale,
                "total_frames": int(total_frames),
            },
            "frames": frames_data,
        }

        # ComfyUI の output フォルダに連番付きで保存
        output_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, output_dir
        )
        file_name = f"{filename}_{counter:05}_.json"
        file_path = os.path.join(full_output_folder, file_name)

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        print(f"[MaskCentroidAreaToJSON] Saved: {file_path} ({total_frames} frames, {out_width}x{out_height} @ {fps}fps)")
        return (file_path,)


NODE_CLASS_MAPPINGS = {
    "VideoInfoExtractor": VideoInfoExtractor,
    "MaskCentroidAreaToJSON": MaskCentroidAreaToJSON,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoInfoExtractor": "Video Info Extractor",
    "MaskCentroidAreaToJSON": "Mask Centroid & Area to JSON",
}
