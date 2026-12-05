import os
import json
import torch
import folder_paths


class MaskCentroidAreaToJSON:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "fps": ("FLOAT", {"default": 30.0, "min": 0.01, "max": 240.0, "step": 0.01}),
                "orig_width": ("INT", {"default": 1920, "min": 0, "max": 16384, "step": 1}),
                "orig_height": ("INT", {"default": 1080, "min": 0, "max": 16384, "step": 1}),
                "scale_by": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 4.0, "step": 0.01}),
                "filename_prefix": ("STRING", {"default": "head_track"}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("json_path",)
    FUNCTION = "export_json"
    OUTPUT_NODE = True
    CATEGORY = "mask/tracking"

    def export_json(self, mask, fps, orig_width, orig_height, scale_by, filename_prefix, threshold):
        # マスクの形状を (B, H, W) に統一
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        total_frames, mask_h, mask_w = mask.shape

        # 元解像度へ戻すための倍率を決定
        # orig_width / orig_height が指定されていれば端数誤差が出ないよう実寸比を優先
        if orig_width > 0 and orig_height > 0:
            scale_x = orig_width / float(mask_w)
            scale_y = orig_height / float(mask_h)
            out_width = orig_width
            out_height = orig_height
        else:
            scale_x = 1.0 / float(scale_by)
            scale_y = 1.0 / float(scale_by)
            out_width = int(round(mask_w * scale_x))
            out_height = int(round(mask_h * scale_y))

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
                "scale_by": float(scale_by),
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

        print(f"[MaskCentroidAreaToJSON] Saved: {file_path} ({total_frames} frames)")
        return (file_path,)


NODE_CLASS_MAPPINGS = {
    "MaskCentroidAreaToJSON": MaskCentroidAreaToJSON,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskCentroidAreaToJSON": "Mask Centroid & Area to JSON",
}
