resolution="720p"
infer_step=30

prompt_id=1

prompt=$(cat examples/${prompt_id}/prompt.txt)

output_dir="result/wan/t2v/dense"

# Video Cfg
video_cfg="Step_${infer_step}-Res_${resolution}"

output_feature="${video_cfg}"

python wan_t2v_inference.py \
    --model_id "/data/haiqwa/zevin_nfs/qyl/models/wan1.3-diffuser" \
    --prompt "In the large cage, two puppies were wagging their tails at each other." \
    --height 480 \
    --width 832 \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern "dense" \
    --output_file "/data/haiqwa/zevin_nfs/qyl/timetest/wan_test.mp4"
