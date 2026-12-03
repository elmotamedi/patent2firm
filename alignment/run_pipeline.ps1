$ErrorActionPreference = "Stop"
$Cpc = "../data/mapping_data/cpc_up_to_level3.json"
$Sic = "../data/mapping_data/SIC_taxonomy_up_to_level3.json"
$Model = "Qwen/Qwen3-Embedding-0.6B"

python pipeline.py stage1 --cpc_taxonomy $Cpc --sic_taxonomy $Sic --outdir output --tag exp01 --embed_model $Model --top_k 5 --sim_th 0.5
$Run = "output/" + (Get-ChildItem output -Directory | Sort-Object Name | Select-Object -Last 1).Name

python pipeline.py stage2 --run_dir $Run --cpc_taxonomy $Cpc --sic_taxonomy $Sic --use_cache
python pipeline.py stage3 --run_dir $Run --cpc_taxonomy $Cpc

foreach ($K in 5, 10, 15) {
    python pipeline.py stage4 --run_dir $Run --cpc_taxonomy $Cpc --sic_taxonomy $Sic --embed_model $Model --top_k $K --sim_th 0.0
    python pipeline.py stage2 --run_dir $Run --cpc_taxonomy $Cpc --sic_taxonomy $Sic --use_cache
    python pipeline.py stage3 --run_dir $Run --cpc_taxonomy $Cpc
}

python generate_alignment_map.py --run_dir $Run --cpc_taxonomy $Cpc --sic_taxonomy $Sic --out "$Run/cpc_to_sic_map.json"
