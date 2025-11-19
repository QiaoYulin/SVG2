##############################################################无修改
# import argparse
# import json
# import os
# from glob import glob
# import math
# from copy import deepcopy

# from termcolor import colored
# import numpy as np
# import torch
# from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel, FlowMatchEulerDiscreteScheduler
# from diffusers.utils import load_image, export_to_video

# from dataloader import load_prompt_or_image
# from svg.timer import print_operator_log_data
# from svg.utils.seed import seed_everything
# from svg.models.hyvideo.inference import replace_hyvideo_flashattention, replace_hyvideo_attention
# from svg.models.hyvideo.utils import get_prompt_length

# from svg.logger import logger

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Generate video from text prompt using Wan-Diffuser")
#     parser.add_argument("--model_id", type=str, default="tencent/HunyuanVideo", help="Model ID to use for generation")
#     parser.add_argument("--data_path", type=str, default=None, help="Path of VBench I2V data suite")
#     parser.add_argument("--prompt", type=str, default="In the large cage, two puppies were wagging their tails at each other.", help="Text prompt for video generation")
#     parser.add_argument("--negative_prompt", type=str, default=None, help="Negative text prompt to avoid certain features")

#     parser.add_argument("--prompt_source", type=str, default="prompt", choices=["prompt", "T2V_Hyv_VBench", "T2V_Hyv_Web", "T2V_Xingyang_Motion", "T2V_Xingyang_VBench"], help="Source of the prompt")
#     parser.add_argument("--prompt_idx", type=int, default=0, help="Index of the prompt")

#     parser.add_argument("--height", type=int, default=720, help="Height of the generated video")
#     parser.add_argument("--width", type=int, default=1280, help="Width of the generated video")
#     parser.add_argument("--num_frames", type=int, default=129, help="Number of frames in the generated video")
#     parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of denoising steps in the generated video")
#     parser.add_argument("--resolution", type=str, default="720p", choices=["480p", "720p"], help="Resolution of the generated video")
#     parser.add_argument("--output_file", type=str, default="output.mp4", help="Output video file name")
#     parser.add_argument("--logging_file", type=str, default=None, help="Path to the logging file.")
#     parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
#     parser.add_argument("--skip_existing", action="store_true", help="Skip generating existing output files")

#     parser.add_argument("--pattern", type=str, default="SAP", choices=["SVG", "dense", "SAP"])
#     parser.add_argument("--first_layers_fp", type=float, default=0.025, help="Only works for best config. Leave the 0, 1, 2, 40, 41 layers in FP")
#     parser.add_argument("--first_times_fp", type=float, default=0.075, help="Only works for best config. Leave the first 10% timestep in FP")

#     # SVG1 specific
#     parser.add_argument("--num_sampled_rows", type=int, default=64, help="The number of sampled rows")
#     parser.add_argument("--sample_mse_max_row", type=int, default=10000, help="The maximum number of rows in attention mask. Prevent OOM.")
#     parser.add_argument("--sparsity", type=float, default=0.25, help="The sparsity of the striped attention pattern. Accepts one or two float values.")

#     # SVG2 specific
#     parser.add_argument("--num_q_centroids", "--qc", type=int, default=50, help="Number of query centroids for SAP.")
#     parser.add_argument("--num_k_centroids", "--kc", type=int, default=200, help="Number of key centroids for SAP.")
#     parser.add_argument("--top_p_kmeans", type=float, default=0.9, help="Top-p threshold for block selection in SAP.")
#     parser.add_argument("--min_kc_ratio", type=float, default=0, help="At least this proportion of key blocks to keep per query block in SAP.")
#     parser.add_argument("--kmeans_iter_init", type=int, default=0, help="Number of KMeans iterations for initialization in SAP.")
#     parser.add_argument("--kmeans_iter_step", type=int, default=0, help="Number of KMeans iterations for other diffusion steps in SAP.")
#     parser.add_argument("--zero_step_kmeans_init", action="store_true", help="Initialize the centroids for the first step in SAP, not after warmup.")

#     args = parser.parse_args()

#     seed_everything(args.seed)

#     # In some cases it will raise RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR
#     torch.backends.cuda.preferred_linalg_library(backend="magma")
    
#     if args.skip_existing:
#         if os.path.exists(args.output_file):
#             logger.info(f"Output file {args.output_file} already exists. Skipping generation.")
#             exit(0)

#     #########################################################
#     # Load the model
#     #########################################################
#     transformer = HunyuanVideoTransformer3DModel.from_pretrained(
#         args.model_id, subfolder="transformer", torch_dtype=torch.bfloat16, revision='refs/pr/18'
#     )
#     flow_shift = 7.0
#     scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)
#     pipe = HunyuanVideoPipeline.from_pretrained(args.model_id, transformer=transformer, scheduler=scheduler, torch_dtype=torch.bfloat16)
#     pipe.vae.enable_tiling()
#     pipe.to("cuda")
    
#     config = pipe.transformer.config

#     #########################################################
#     # Translate the percentage of warmup of layers and timesteps to the actual layers and timesteps
#     #########################################################
#     ref_scheduler = deepcopy(pipe.scheduler)
#     ref_scheduler.set_timesteps(args.num_inference_steps)
#     ref_timesteps = ref_scheduler.timesteps
#     total_layers = config.num_layers + config.num_single_layers
    
#     num_fp_timesteps = math.floor(args.first_times_fp * args.num_inference_steps)
#     num_fp_layers = math.floor(args.first_layers_fp * total_layers)
#     if num_fp_timesteps > 0:
#         args.first_times_fp = ref_scheduler.timesteps[num_fp_timesteps - 1] - 1
#     else:
#         args.first_times_fp = 1001 # 1000 is the first timestep
#     args.first_layers_fp = num_fp_layers
    
#     logger.info(f"Warmup of Timesteps: {num_fp_timesteps} / {args.num_inference_steps} || {args.first_times_fp} / 1000 use FP")
#     logger.info(f"Warmup of Layers: {num_fp_layers} / {total_layers} use FP")
    
#     #########################################################
#     # Load the prompt and image path
#     #########################################################
#     args.prompt, _ = load_prompt_or_image(args.prompt_source, args.prompt_idx, args.prompt, None)

#     if args.prompt is None:
#         print(colored("Using default prompt", "red"))
#         args.prompt = "A cat walks on the grass, realistic"

#     if args.negative_prompt is None:
#         args.negative_prompt = "Aerial view, aerial view, overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, bad eyes, bad limbs, distortion"
    
#     prompt_length = get_prompt_length(pipe, args.prompt)
#     print(f"Prompt length: {prompt_length}")

#     #########################################################
#     # Replace the attention
#     #########################################################
#     replace_hyvideo_flashattention(pipe)

#     if args.pattern == "SVG":
#         replace_hyvideo_attention(
#             pipe,
#             args.height,
#             args.width,
#             args.num_frames,
#             prompt_length,
#             first_layers_fp=args.first_layers_fp,
#             first_times_fp=args.first_times_fp,
#             pattern=args.pattern,
#             # SVG specific
#             num_sampled_rows=args.num_sampled_rows,
#             sample_mse_max_row=args.sample_mse_max_row,
#             sparsity=args.sparsity,
#         )
#     elif args.pattern == "SAP":
#         replace_hyvideo_attention(
#             pipe,
#             args.height,
#             args.width,
#             args.num_frames,
#             prompt_length,
#             first_layers_fp=args.first_layers_fp,
#             first_times_fp=args.first_times_fp,
#             pattern=args.pattern,
#             # SAP specific
#             num_q_centroids=args.num_q_centroids,
#             num_k_centroids=args.num_k_centroids,
#             top_p_kmeans=args.top_p_kmeans,
#             min_kc_ratio=args.min_kc_ratio,
#             logging_file=args.logging_file,
#             kmeans_iter_init=args.kmeans_iter_init,
#             kmeans_iter_step=args.kmeans_iter_step,
#             zero_step_kmeans_init=args.zero_step_kmeans_init,
#         )
#     else:
#         assert args.pattern == "dense", f"Invalid pattern: {args.pattern}"
        
#     # Print time logger
#     for layer_idx, block in enumerate(pipe.transformer.transformer_blocks):
#         block.register_forward_hook(print_operator_log_data)
#     for layer_idx, block in enumerate(pipe.transformer.single_transformer_blocks):
#         block.register_forward_hook(print_operator_log_data)

#     #########################################################
#     # Generate the video
#     #########################################################
#     output = pipe(
#         prompt=args.prompt,
#         negative_prompt=args.negative_prompt,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         guidance_scale=6.0,
#         num_inference_steps=args.num_inference_steps,
#     ).frames[0]

#     # Create parent directory for output file if it doesn't exist
#     output_dir = os.path.dirname(args.output_file)
#     if output_dir and not os.path.exists(output_dir):
#         os.makedirs(output_dir, exist_ok=True)

#     export_to_video(output, args.output_file, fps=24)


##########################################################能运行
# import argparse
# import json
# import os
# from glob import glob
# import math
# from copy import deepcopy

# from termcolor import colored
# import numpy as np
# import torch
# from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel, FlowMatchEulerDiscreteScheduler
# from diffusers.utils import load_image, export_to_video

# from dataloader import load_prompt_or_image
# from svg.timer import print_operator_log_data
# from svg.utils.seed import seed_everything
# from svg.models.hyvideo.inference import replace_hyvideo_flashattention, replace_hyvideo_attention
# from svg.models.hyvideo.utils import get_prompt_length

# from svg.logger import logger

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Generate video from text prompt using Wan-Diffuser")
#     parser.add_argument("--model_id", type=str, default="tencent/HunyuanVideo", help="Model ID to use for generation")
#     parser.add_argument("--data_path", type=str, default=None, help="Path of VBench I2V data suite")
#     parser.add_argument("--prompt", type=str, default="In the large cage, two puppies were wagging their tails at each other.", help="Text prompt for video generation")
#     parser.add_argument("--negative_prompt", type=str, default=None, help="Negative text prompt to avoid certain features")

#     parser.add_argument("--prompt_source", type=str, default="prompt", choices=["prompt", "T2V_Hyv_VBench", "T2V_Hyv_Web", "T2V_Xingyang_Motion", "T2V_Xingyang_VBench"], help="Source of the prompt")
#     parser.add_argument("--prompt_idx", type=int, default=0, help="Index of the prompt")

#     parser.add_argument("--height", type=int, default=480, help="Height of the generated video")
#     parser.add_argument("--width", type=int, default=480, help="Width of the generated video")
#     parser.add_argument("--num_frames", type=int, default=33, help="Number of frames in the generated video")
#     parser.add_argument("--num_inference_steps", type=int, default=30, help="Number of denoising steps in the generated video")
#     parser.add_argument("--resolution", type=str, default="480p", choices=["480p", "720p"], help="Resolution of the generated video")
#     parser.add_argument("--output_file", type=str, default="output.mp4", help="Output video file name")
#     parser.add_argument("--logging_file", type=str, default=None, help="Path to the logging file.")
#     parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
#     parser.add_argument("--skip_existing", action="store_true", help="Skip generating existing output files")

#     parser.add_argument("--pattern", type=str, default="SAP", choices=["SVG", "dense", "SAP"])
#     parser.add_argument("--first_layers_fp", type=float, default=0.025, help="Only works for best config. Leave the 0, 1, 2, 40, 41 layers in FP")
#     parser.add_argument("--first_times_fp", type=float, default=0.075, help="Only works for best config. Leave the first 10% timestep in FP")

#     # SVG1 specific
#     parser.add_argument("--num_sampled_rows", type=int, default=64, help="The number of sampled rows")
#     parser.add_argument("--sample_mse_max_row", type=int, default=10000, help="The maximum number of rows in attention mask. Prevent OOM.")
#     parser.add_argument("--sparsity", type=float, default=0.25, help="The sparsity of the striped attention pattern. Accepts one or two float values.")

#     # SVG2 specific
#     parser.add_argument("--num_q_centroids", "--qc", type=int, default=50, help="Number of query centroids for SAP.")
#     parser.add_argument("--num_k_centroids", "--kc", type=int, default=200, help="Number of key centroids for SAP.")
#     parser.add_argument("--top_p_kmeans", type=float, default=0.9, help="Top-p threshold for block selection in SAP.")
#     parser.add_argument("--min_kc_ratio", type=float, default=0, help="At least this proportion of key blocks to keep per query block in SAP.")
#     parser.add_argument("--kmeans_iter_init", type=int, default=0, help="Number of KMeans iterations for initialization in SAP.")
#     parser.add_argument("--kmeans_iter_step", type=int, default=0, help="Number of KMeans iterations for other diffusion steps in SAP.")
#     parser.add_argument("--zero_step_kmeans_init", action="store_true", help="Initialize the centroids for the first step in SAP, not after warmup.")

#     args = parser.parse_args()

#     seed_everything(args.seed)

#     # In some cases it will raise RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR
#     torch.backends.cuda.preferred_linalg_library(backend="magma")
    
#     if args.skip_existing:
#         if os.path.exists(args.output_file):
#             logger.info(f"Output file {args.output_file} already exists. Skipping generation.")
#             exit(0)

#     #########################################################
#     # Load the model
#     #########################################################
#     transformer = HunyuanVideoTransformer3DModel.from_pretrained(
#         args.model_id, subfolder="transformer", torch_dtype=torch.bfloat16    #, revision='refs/pr/18'
#     )
#     flow_shift = 7.0
#     scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)
#     pipe = HunyuanVideoPipeline.from_pretrained(args.model_id, transformer=transformer, scheduler=scheduler, torch_dtype=torch.bfloat16)
#     pipe.vae.enable_tiling()
#     pipe.to("cuda")
    
#     config = pipe.transformer.config

#     #########################################################
#     # Translate the percentage of warmup of layers and timesteps to the actual layers and timesteps
#     #########################################################
#     ref_scheduler = deepcopy(pipe.scheduler)
#     ref_scheduler.set_timesteps(args.num_inference_steps)
#     ref_timesteps = ref_scheduler.timesteps
#     total_layers = config.num_layers + config.num_single_layers
    
#     num_fp_timesteps = math.floor(args.first_times_fp * args.num_inference_steps)
#     num_fp_layers = math.floor(args.first_layers_fp * total_layers)
#     if num_fp_timesteps > 0:
#         args.first_times_fp = ref_scheduler.timesteps[num_fp_timesteps - 1] - 1
#     else:
#         args.first_times_fp = 1001 # 1000 is the first timestep
#     args.first_layers_fp = num_fp_layers
    
#     logger.info(f"Warmup of Timesteps: {num_fp_timesteps} / {args.num_inference_steps} || {args.first_times_fp} / 1000 use FP")
#     logger.info(f"Warmup of Layers: {num_fp_layers} / {total_layers} use FP")
    
#     #########################################################
#     # Load the prompt and image path
#     #########################################################
#     args.prompt, _ = load_prompt_or_image(args.prompt_source, args.prompt_idx, args.prompt, None)

#     if args.prompt is None:
#         print(colored("Using default prompt", "red"))
#         args.prompt = "A cat walks on the grass, realistic"

#     if args.negative_prompt is None:
#         args.negative_prompt = "Aerial view, aerial view, overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, bad eyes, bad limbs, distortion"
    
#     prompt_length = get_prompt_length(pipe, args.prompt)
#     print(f"Prompt length: {prompt_length}")

#     #########################################################
#     # Replace the attention
#     #########################################################
#     replace_hyvideo_flashattention(pipe)

#     if args.pattern == "SVG":
#         replace_hyvideo_attention(
#             pipe,
#             args.height,
#             args.width,
#             args.num_frames,
#             prompt_length,
#             first_layers_fp=args.first_layers_fp,
#             first_times_fp=args.first_times_fp,
#             pattern=args.pattern,
#             # SVG specific
#             num_sampled_rows=args.num_sampled_rows,
#             sample_mse_max_row=args.sample_mse_max_row,
#             sparsity=args.sparsity,
#         )
#     elif args.pattern == "SAP":
#         replace_hyvideo_attention(
#             pipe,
#             args.height,
#             args.width,
#             args.num_frames,
#             prompt_length,
#             first_layers_fp=args.first_layers_fp,
#             first_times_fp=args.first_times_fp,
#             pattern=args.pattern,
#             # SAP specific
#             num_q_centroids=args.num_q_centroids,
#             num_k_centroids=args.num_k_centroids,
#             top_p_kmeans=args.top_p_kmeans,
#             min_kc_ratio=args.min_kc_ratio,
#             logging_file=args.logging_file,
#             kmeans_iter_init=args.kmeans_iter_init,
#             kmeans_iter_step=args.kmeans_iter_step,
#             zero_step_kmeans_init=args.zero_step_kmeans_init,
#         )
#     else:
#         assert args.pattern == "dense", f"Invalid pattern: {args.pattern}"
        
#     # Print time logger
#     for layer_idx, block in enumerate(pipe.transformer.transformer_blocks):
#         block.register_forward_hook(print_operator_log_data)
#     for layer_idx, block in enumerate(pipe.transformer.single_transformer_blocks):
#         block.register_forward_hook(print_operator_log_data)

#     #########################################################
#     # Generate the video
#     #########################################################
#     output = pipe(
#         prompt=args.prompt,
#         negative_prompt=args.negative_prompt,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         guidance_scale=6.0,
#         num_inference_steps=args.num_inference_steps,
#     ).frames[0]

#     # Create parent directory for output file if it doesn't exist
#     output_dir = os.path.dirname(args.output_file)
#     if output_dir and not os.path.exists(output_dir):
#         os.makedirs(output_dir, exist_ok=True)

#     export_to_video(output, args.output_file, fps=24)


#########################################################.pikle文件
import argparse
import json
import os
from glob import glob
import math
from copy import deepcopy
import pickle  # 新增：用于保存内存快照
from datetime import datetime  # 新增：生成时间戳文件名

from termcolor import colored
import numpy as np
import torch
from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel, FlowMatchEulerDiscreteScheduler
from diffusers.utils import load_image, export_to_video

from dataloader import load_prompt_or_image
from svg.timer import print_operator_log_data
from svg.utils.seed import seed_everything
from svg.models.hyvideo.inference import replace_hyvideo_flashattention, replace_hyvideo_attention
from svg.models.hyvideo.utils import get_prompt_length

from svg.logger import logger

if __name__ == "__main__":
    ########################################################
    # 新增1：开启内存历史记录（记录所有内存分配/释放事件）
    ########################################################
    torch.cuda.memory._record_memory_history(max_entries=2000000)  # 记录最大20万条事件，避免内存溢出
    logger.info("已开启CUDA内存历史记录，将在生成完成后保存快照文件")

    parser = argparse.ArgumentParser(description="Generate video from text prompt using Wan-Diffuser")
    parser.add_argument("--model_id", type=str, default="tencent/HunyuanVideo", help="Model ID to use for generation")
    parser.add_argument("--data_path", type=str, default=None, help="Path of VBench I2V data suite")
    parser.add_argument("--prompt", type=str, default="In the large cage, two puppies were wagging their tails at each other.", help="Text prompt for video generation")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative text prompt to avoid certain features")

    parser.add_argument("--prompt_source", type=str, default="prompt", choices=["prompt", "T2V_Hyv_VBench", "T2V_Hyv_Web", "T2V_Xingyang_Motion", "T2V_Xingyang_VBench"], help="Source of the prompt")
    parser.add_argument("--prompt_idx", type=int, default=0, help="Index of the prompt")

    parser.add_argument("--height", type=int, default=480, help="Height of the generated video")
    parser.add_argument("--width", type=int, default=480, help="Width of the generated video")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames in the generated video")
    parser.add_argument("--num_inference_steps", type=int, default=30, help="Number of denoising steps in the generated video")
    parser.add_argument("--resolution", type=str, default="480p", choices=["480p", "720p"], help="Resolution of the generated video")
    parser.add_argument("--output_file", type=str, default="output.mp4", help="Output video file name")
    parser.add_argument("--logging_file", type=str, default=None, help="Path to the logging file.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
    parser.add_argument("--skip_existing", action="store_true", help="Skip generating existing output files")

    parser.add_argument("--pattern", type=str, default="SAP", choices=["SVG", "dense", "SAP"])
    parser.add_argument("--first_layers_fp", type=float, default=0.025, help="Only works for best config. Leave the 0, 1, 2, 40, 41 layers in FP")
    parser.add_argument("--first_times_fp", type=float, default=0.075, help="Only works for best config. Leave the first 10% timestep in FP")

    # SVG1 specific
    parser.add_argument("--num_sampled_rows", type=int, default=64, help="The number of sampled rows")
    parser.add_argument("--sample_mse_max_row", type=int, default=10000, help="The maximum number of rows in attention mask. Prevent OOM.")
    parser.add_argument("--sparsity", type=float, default=0.25, help="The sparsity of the striped attention pattern. Accepts one or two float values.")

    # SVG2 specific
    parser.add_argument("--num_q_centroids", "--qc", type=int, default=50, help="Number of query centroids for SAP.")
    parser.add_argument("--num_k_centroids", "--kc", type=int, default=200, help="Number of key centroids for SAP.")
    parser.add_argument("--top_p_kmeans", type=float, default=0.9, help="Top-p threshold for block selection in SAP.")
    parser.add_argument("--min_kc_ratio", type=float, default=0, help="At least this proportion of key blocks to keep per query block in SAP.")
    parser.add_argument("--kmeans_iter_init", type=int, default=0, help="Number of KMeans iterations for initialization in SAP.")
    parser.add_argument("--kmeans_iter_step", type=int, default=0, help="Number of KMeans iterations for other diffusion steps in SAP.")
    parser.add_argument("--zero_step_kmeans_init", action="store_true", help="Initialize the centroids for the first step in SAP, not after warmup.")

    args = parser.parse_args()

    seed_everything(args.seed)

    # In some cases it will raise RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR
    torch.backends.cuda.preferred_linalg_library(backend="magma")
    
    if args.skip_existing:
        if os.path.exists(args.output_file):
            logger.info(f"Output file {args.output_file} already exists. Skipping generation.")
            exit(0)


    #########################################################
    # Load the model
    #########################################################
    transformer = HunyuanVideoTransformer3DModel.from_pretrained(
        args.model_id, subfolder="transformer", torch_dtype=torch.bfloat16    #, revision='refs/pr/18'
    )
    flow_shift = 7.0
    scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)
    pipe = HunyuanVideoPipeline.from_pretrained(args.model_id, transformer=transformer, scheduler=scheduler, torch_dtype=torch.bfloat16)
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    # pipe.to("cuda")
    
    config = pipe.transformer.config

    #########################################################
    # Translate the percentage of warmup of layers and timesteps to the actual layers and timesteps
    #########################################################
    ref_scheduler = deepcopy(pipe.scheduler)
    ref_scheduler.set_timesteps(args.num_inference_steps)
    ref_timesteps = ref_scheduler.timesteps
    total_layers = config.num_layers + config.num_single_layers
    
    num_fp_timesteps = math.floor(args.first_times_fp * args.num_inference_steps)
    num_fp_layers = math.floor(args.first_layers_fp * total_layers)
    if num_fp_timesteps > 0:
        args.first_times_fp = ref_scheduler.timesteps[num_fp_timesteps - 1] - 1
    else:
        args.first_times_fp = 1001 # 1000 is the first timestep
    args.first_layers_fp = num_fp_layers
    
    logger.info(f"Warmup of Timesteps: {num_fp_timesteps} / {args.num_inference_steps} || {args.first_times_fp} / 1000 use FP")
    logger.info(f"Warmup of Layers: {num_fp_layers} / {total_layers} use FP")
    
    #########################################################
    # Load the prompt and image path
    #########################################################
    args.prompt, _ = load_prompt_or_image(args.prompt_source, args.prompt_idx, args.prompt, None)

    if args.prompt is None:
        print(colored("Using default prompt", "red"))
        args.prompt = "A cat walks on the grass, realistic"

    if args.negative_prompt is None:
        args.negative_prompt = "Aerial view, aerial view, overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, bad eyes, bad limbs, distortion"
    
    prompt_length = get_prompt_length(pipe, args.prompt)
    print(f"Prompt length: {prompt_length}")

    #########################################################
    # Replace the attention
    #########################################################
    replace_hyvideo_flashattention(pipe)

    if args.pattern == "SVG":
        replace_hyvideo_attention(
            pipe,
            args.height,
            args.width,
            args.num_frames,
            prompt_length,
            first_layers_fp=args.first_layers_fp,
            first_times_fp=args.first_times_fp,
            pattern=args.pattern,
            # SVG specific
            num_sampled_rows=args.num_sampled_rows,
            sample_mse_max_row=args.sample_mse_max_row,
            sparsity=args.sparsity,
        )
    elif args.pattern == "SAP":
        replace_hyvideo_attention(
            pipe,
            args.height,
            args.width,
            args.num_frames,
            prompt_length,
            first_layers_fp=args.first_layers_fp,
            first_times_fp=args.first_times_fp,
            pattern=args.pattern,
            # SAP specific
            num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids,
            top_p_kmeans=args.top_p_kmeans,
            min_kc_ratio=args.min_kc_ratio,
            logging_file=args.logging_file,
            kmeans_iter_init=args.kmeans_iter_init,
            kmeans_iter_step=args.kmeans_iter_step,
            zero_step_kmeans_init=args.zero_step_kmeans_init,
        )
    else:
        assert args.pattern == "dense", f"Invalid pattern: {args.pattern}"
        
    # Print time logger
    for layer_idx, block in enumerate(pipe.transformer.transformer_blocks):
        block.register_forward_hook(print_operator_log_data)
    for layer_idx, block in enumerate(pipe.transformer.single_transformer_blocks):
        block.register_forward_hook(print_operator_log_data)

    #########################################################
    # Generate the video
    #########################################################
    output = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        guidance_scale=6.0,
        num_inference_steps=args.num_inference_steps,
    ).frames[0]

    #########################################################
    # 新增2：生成并保存内存快照（.pickle文件）
    #########################################################
    # 生成带时间戳的文件名，避免覆盖
    snapshot_filename = f"hunyuan_memory_snapshot_{datetime.now().strftime('%Y%m%d%H%M%S')}.pickle"

    torch.cuda.memory._dump_snapshot(snapshot_filename)
    logger.info(f"内存快照已保存至: {os.path.abspath(snapshot_filename)}")

    # Create parent directory for output file if it doesn't exist
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    export_to_video(output, args.output_file, fps=16)



#####################################################模型内存分析

# import argparse
# import json
# import os
# from glob import glob
# import math
# from copy import deepcopy
# import pickle
# from datetime import datetime
# import psutil  # 新增：内存监控相关

# from termcolor import colored
# import numpy as np
# import torch
# from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel, FlowMatchEulerDiscreteScheduler
# from diffusers.utils import load_image, export_to_video

# from dataloader import load_prompt_or_image
# from svg.timer import print_operator_log_data
# from svg.utils.seed import seed_everything
# from svg.models.hyvideo.inference import replace_hyvideo_flashattention, replace_hyvideo_attention
# from svg.models.hyvideo.utils import get_prompt_length

# from svg.logger import logger

# # 新增：内存监控工具函数
# def get_cpu_memory():
#     """获取当前进程的CPU内存使用（MB）"""
#     process = psutil.Process(os.getpid())
#     return process.memory_info().rss / 1024 / 1024  # 转换为MB

# def get_gpu_memory():
#     """获取当前GPU已分配内存（MB）"""
#     if torch.cuda.is_available():
#         return torch.cuda.memory_allocated() / 1024 / 1024  # 已分配内存
#     return 0.0

# def log_memory(tag, pre_cpu, pre_gpu, log_file=None):
#     """计算并记录内存消耗"""
#     post_cpu = get_cpu_memory()
#     post_gpu = get_gpu_memory()
#     cpu_diff = post_cpu - pre_cpu
#     gpu_diff = post_gpu - pre_gpu
#     log_msg = (
#         f"[{datetime.now()}] 模块: {tag} | "
#         f"CPU消耗: {cpu_diff:.2f} MB (当前: {post_cpu:.2f} MB) | "
#         f"GPU消耗: {gpu_diff:.2f} MB (当前: {post_gpu:.2f} MB)"
#     )
#     print(log_msg)
#     if log_file:
#         with open(log_file, "a") as f:
#             f.write(log_msg + "\n")
#     return post_cpu, post_gpu  # 返回当前内存，方便后续链式监控

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Generate video from text prompt using Wan-Diffuser")
#     parser.add_argument("--model_id", type=str, default="tencent/HunyuanVideo", help="Model ID to use for generation")
#     parser.add_argument("--data_path", type=str, default=None, help="Path of VBench I2V data suite")
#     parser.add_argument("--prompt", type=str, default="In the large cage, two puppies were wagging their tails at each other.", help="Text prompt for video generation")
#     parser.add_argument("--negative_prompt", type=str, default=None, help="Negative text prompt to avoid certain features")

#     parser.add_argument("--prompt_source", type=str, default="prompt", choices=["prompt", "T2V_Hyv_VBench", "T2V_Hyv_Web", "T2V_Xingyang_Motion", "T2V_Xingyang_VBench"], help="Source of the prompt")
#     parser.add_argument("--prompt_idx", type=int, default=0, help="Index of the prompt")

#     parser.add_argument("--height", type=int, default=480, help="Height of the generated video")
#     parser.add_argument("--width", type=int, default=480, help="Width of the generated video")
#     parser.add_argument("--num_frames", type=int, default=81, help="Number of frames in the generated video")
#     parser.add_argument("--num_inference_steps", type=int, default=30, help="Number of denoising steps in the generated video")
#     parser.add_argument("--resolution", type=str, default="480p", choices=["480p", "720p"], help="Resolution of the generated video")
#     parser.add_argument("--output_file", type=str, default="output.mp4", help="Output video file name")
#     parser.add_argument("--logging_file", type=str, default=None, help="Path to the logging file.")
#     parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")
#     parser.add_argument("--skip_existing", action="store_true", help="Skip generating existing output files")

#     parser.add_argument("--pattern", type=str, default="SAP", choices=["SVG", "dense", "SAP"])
#     parser.add_argument("--first_layers_fp", type=float, default=0.025, help="Only works for best config. Leave the 0, 1, 2, 40, 41 layers in FP")
#     parser.add_argument("--first_times_fp", type=float, default=0.075, help="Only works for best config. Leave the first 10% timestep in FP")

#     # SVG1 specific
#     parser.add_argument("--num_sampled_rows", type=int, default=64, help="The number of sampled rows")
#     parser.add_argument("--sample_mse_max_row", type=int, default=10000, help="The maximum number of rows in attention mask. Prevent OOM.")
#     parser.add_argument("--sparsity", type=float, default=0.25, help="The sparsity of the striped attention pattern. Accepts one or two float values.")

#     # SVG2 specific
#     parser.add_argument("--num_q_centroids", "--qc", type=int, default=50, help="Number of query centroids for SAP.")
#     parser.add_argument("--num_k_centroids", "--kc", type=int, default=200, help="Number of key centroids for SAP.")
#     parser.add_argument("--top_p_kmeans", type=float, default=0.9, help="Top-p threshold for block selection in SAP.")
#     parser.add_argument("--min_kc_ratio", type=float, default=0, help="At least this proportion of key blocks to keep per query block in SAP.")
#     parser.add_argument("--kmeans_iter_init", type=int, default=0, help="Number of KMeans iterations for initialization in SAP.")
#     parser.add_argument("--kmeans_iter_step", type=int, default=0, help="Number of KMeans iterations for other diffusion steps in SAP.")
#     parser.add_argument("--zero_step_kmeans_init", action="store_true", help="Initialize the centroids for the first step in SAP, not after warmup.")

#     args = parser.parse_args()

#     # 新增：初始化内存日志文件
#     memory_log_file = f"memory_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
#     print(f"内存日志将保存至: {memory_log_file}")

#     seed_everything(args.seed)

#     # In some cases it will raise RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR
#     torch.backends.cuda.preferred_linalg_library(backend="magma")
    
#     if args.skip_existing:
#         if os.path.exists(args.output_file):
#             logger.info(f"Output file {args.output_file} already exists. Skipping generation.")
#             exit(0)


#     #########################################################
#     # Load the model
#     #########################################################
#     # 新增：记录模型加载前内存
#     pre_cpu, pre_gpu = get_cpu_memory(), get_gpu_memory()

#     transformer = HunyuanVideoTransformer3DModel.from_pretrained(
#         args.model_id, subfolder="transformer", torch_dtype=torch.bfloat16
#     )
#     flow_shift = 7.0
#     scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)
#     pipe = HunyuanVideoPipeline.from_pretrained(args.model_id, transformer=transformer, scheduler=scheduler, torch_dtype=torch.bfloat16)
#     pipe.vae.enable_tiling()
#     pipe.enable_model_cpu_offload()
    
#     # 新增：记录模型加载后内存消耗
#     pre_cpu, pre_gpu = log_memory(
#         "模型加载（transformer + pipeline）", 
#         pre_cpu, pre_gpu, 
#         memory_log_file
#     )

#     config = pipe.transformer.config

#     #########################################################
#     # Translate the percentage of warmup of layers and timesteps to the actual layers and timesteps
#     #########################################################
#     ref_scheduler = deepcopy(pipe.scheduler)
#     ref_scheduler.set_timesteps(args.num_inference_steps)
#     ref_timesteps = ref_scheduler.timesteps
#     total_layers = config.num_layers + config.num_single_layers
    
#     num_fp_timesteps = math.floor(args.first_times_fp * args.num_inference_steps)
#     num_fp_layers = math.floor(args.first_layers_fp * total_layers)
#     if num_fp_timesteps > 0:
#         args.first_times_fp = ref_scheduler.timesteps[num_fp_timesteps - 1] - 1
#     else:
#         args.first_times_fp = 1001 # 1000 is the first timestep
#     args.first_layers_fp = num_fp_layers
    
#     logger.info(f"Warmup of Timesteps: {num_fp_timesteps} / {args.num_inference_steps} || {args.first_times_fp} / 1000 use FP")
#     logger.info(f"Warmup of Layers: {num_fp_layers} / {total_layers} use FP")
    
#     #########################################################
#     # Load the prompt and image path
#     #########################################################
#     args.prompt, _ = load_prompt_or_image(args.prompt_source, args.prompt_idx, args.prompt, None)

#     if args.prompt is None:
#         print(colored("Using default prompt", "red"))
#         args.prompt = "A cat walks on the grass, realistic"

#     if args.negative_prompt is None:
#         args.negative_prompt = "Aerial view, aerial view, overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, bad eyes, bad limbs, distortion"
    
#     prompt_length = get_prompt_length(pipe, args.prompt)
#     print(f"Prompt length: {prompt_length}")

#     #########################################################
#     # Replace the attention
#     #########################################################
#     # 新增：记录注意力替换前内存
#     pre_cpu_attn, pre_gpu_attn = get_cpu_memory(), get_gpu_memory()

#     replace_hyvideo_flashattention(pipe)

#     if args.pattern == "SVG":
#         replace_hyvideo_attention(
#             pipe,
#             args.height,
#             args.width,
#             args.num_frames,
#             prompt_length,
#             first_layers_fp=args.first_layers_fp,
#             first_times_fp=args.first_times_fp,
#             pattern=args.pattern,
#             # SVG specific
#             num_sampled_rows=args.num_sampled_rows,
#             sample_mse_max_row=args.sample_mse_max_row,
#             sparsity=args.sparsity,
#         )
#     elif args.pattern == "SAP":
#         replace_hyvideo_attention(
#             pipe,
#             args.height,
#             args.width,
#             args.num_frames,
#             prompt_length,
#             first_layers_fp=args.first_layers_fp,
#             first_times_fp=args.first_times_fp,
#             pattern=args.pattern,
#             # SAP specific
#             num_q_centroids=args.num_q_centroids,
#             num_k_centroids=args.num_k_centroids,
#             top_p_kmeans=args.top_p_kmeans,
#             min_kc_ratio=args.min_kc_ratio,
#             logging_file=args.logging_file,
#             kmeans_iter_init=args.kmeans_iter_init,
#             kmeans_iter_step=args.kmeans_iter_step,
#             zero_step_kmeans_init=args.zero_step_kmeans_init,
#         )
#     else:
#         assert args.pattern == "dense", f"Invalid pattern: {args.pattern}"
        
#     # 新增：记录注意力替换后内存消耗
#     log_memory(
#         f"注意力机制替换（模式: {args.pattern}）", 
#         pre_cpu_attn, pre_gpu_attn, 
#         memory_log_file
#     )

#     #########################################################
#     # 新增：注册组合钩子（时间+内存监控）
#     #########################################################
#     def combined_hook(module, input, output):
#         """组合钩子：同时记录时间和内存"""
#         # 原有时间日志
#         print_operator_log_data(module, input, output)
#         # 内存监控
#         module_id = str(id(module))[:4]  # 修复：先转字符串再切片
#         module_name = f"{module.__class__.__name__}_{module_id}"
#         pre_cpu = get_cpu_memory()
#         pre_gpu = get_gpu_memory()
#         log_memory(
#             f"Transformer Block: {module_name}", 
#             pre_cpu, pre_gpu, 
#             memory_log_file
#         )

#     # 注册钩子（替代原有单独的时间钩子）
#     for layer_idx, block in enumerate(pipe.transformer.transformer_blocks):
#         block.register_forward_hook(combined_hook)
#     for layer_idx, block in enumerate(pipe.transformer.single_transformer_blocks):
#         block.register_forward_hook(combined_hook)

#     #########################################################
#     # Generate the video
#     #########################################################
#     # 新增：记录生成前内存（清理GPU缓存避免干扰）
#     torch.cuda.empty_cache()
#     pre_cpu_gen, pre_gpu_gen = get_cpu_memory(), get_gpu_memory()

#     output = pipe(
#         prompt=args.prompt,
#         negative_prompt=args.negative_prompt,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         guidance_scale=6.0,
#         num_inference_steps=args.num_inference_steps,
#     ).frames[0]

#     # 新增：记录生成后内存消耗
#     log_memory(
#         "视频生成（完整推理过程）", 
#         pre_cpu_gen, pre_gpu_gen, 
#         memory_log_file
#     )

#     # 新增：记录视频导出前内存
#     pre_cpu_export, pre_gpu_export = get_cpu_memory(), get_gpu_memory()

#     # Create parent directory for output file if it doesn't exist
#     output_dir = os.path.dirname(args.output_file)
#     if output_dir and not os.path.exists(output_dir):
#         os.makedirs(output_dir, exist_ok=True)

#     export_to_video(output, args.output_file, fps=16)

#     # 新增：记录视频导出后内存消耗
#     log_memory(
#         "视频导出（export_to_video）", 
#         pre_cpu_export, pre_gpu_export, 
#         memory_log_file
#     )