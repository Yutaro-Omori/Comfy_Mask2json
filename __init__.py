import os
import gc
import json
import torch
import folder_paths


class VideoInfoExtractor:
    """ComfyUI標準の Load Video (VIDEO型) から FPS と解像度を省メモリで抽出するノード"""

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

        # 解像度の取得（デコード不要なメソッドを優先）
        if hasattr(video, "get_dimensions"):
            try:
                w, h = video.get_dimensions()
                width, height = int(w), int(h)
            except Exception:
                pass

        # FPSの取得（軽量メソッドがあれば優先）
        if hasattr(video, "get_frame_rate"):
            try:
                fps = float(video.get_frame_rate())
            except Exception:
                pass
        elif hasattr(video, "frame_rate") and video.frame_rate is not None:
            fps = float(video.frame_rate)
        elif hasattr(video, "get_components"):
            components = video.get_components()
            if hasattr(components, "frame_rate") and components.frame_rate is not None:
                fps = float(components.frame_rate)
            if (width == 0 or height == 0) and hasattr(components, "images") and components.images is not None:
                height = int(components.images.shape[1])
                width = int(components.images.shape[2])
            del components
            gc.collect()

        video_meta = {
            "fps": round(fps, 4),
            "width": width,
            "height": height,
        }

        print(f"[VideoInfoExtractor] fps={video_meta['fps']}, width={width}, height={height}")
        return (video_meta, video_meta["fps"], width, height)


class MaskCentroidAreaToJSON:
    """マスクバッチから重心と面積を省メモリで算出しJSON保存するノード"""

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

    @torch.no_grad()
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
        if video_meta is not None:
            fps = float(video_meta.get("fps", fps))
            orig_width = int(video_meta.get("width", orig_width))
            orig_height = int(video_meta.get("height", orig_height))

        # CPU上で処理してGPU/MPSのメモリ不足を防ぐ
        mask_cpu = mask.detach().to("cpu")
        if mask_cpu.ndim == 2:
            mask_cpu = mask_cpu.unsqueeze(0)

        total_frames, mask_h, mask_w = mask_cpu.shape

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

        # 座標計算用の1次元インデックス（省メモリ）
        y_indices = torch.arange(mask_h, dtype=torch.float64)
        x_indices = torch.arange(mask_w, dtype=torch.float64)

        frames_data = []

        for idx in range(total_frames):
            frame_mask = (mask_cpu[idx] > threshold)
            area = int(frame_mask.sum().item())

            if area == 0:
                frames_data.append({
                    "frame": idx,
                    "x": None,
                    "y": None,
                    "area": 0,
                })
            else:
                # 各行・各列の合計から重心を計算（巨大配列を作らない）
                row_counts = frame_mask.sum(dim=1, dtype=torch.float64)
                col_counts = frame_mask.sum(dim=0, dtype=torch.float64)

                mean_y = (row_counts * y_indices).sum().item() / area
                mean_x = (col_counts * x_indices).sum().item() / area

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
