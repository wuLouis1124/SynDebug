if [ -f ".env" ]; then
  set -a
  . ./.env
  set +a
fi

export PYTHONPATH=$PYTHONPATH:$(pwd)
: "${GRAPH_INDEX_DIR:=$(pwd)/index_data/Loc-Bench_V1/graph_index_v2.3}"
: "${BM25_INDEX_DIR:=$(pwd)/index_data/Loc-Bench_V1/BM25_index}"
export GRAPH_INDEX_DIR
export BM25_INDEX_DIR

result_path='YOUR_OUTPUT_PATH'
echo $result_path
mkdir -p $result_path

python auto_search_main.py \
    --dataset 'czlll/SWE-bench_Lite' \
    --split 'test' \
    --model 'azure/gpt-4o' \
    --localize \
    --merge \
    --output_folder $result_path/location \
    --eval_n_limit 300 \
    --num_processes 50 \
    --use_function_calling \
    --simple_desc
