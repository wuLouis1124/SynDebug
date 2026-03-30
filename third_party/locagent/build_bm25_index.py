import argparse
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path
import subprocess
import torch.multiprocessing as mp
import os.path as osp

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# from dependency_graph.build_graph import build_graph, VERSION
from chief_loc.dataset import load_benchmark_rows
from util.benchmark.setup_repo import setup_repo
from util.env_loader import load_project_env

load_project_env(override=True)

from plugins.location_tools.retriever.bm25_retriever import (
    build_code_retriever_from_repo as build_code_retriever
)


def list_folders(path):
    return [p.name for p in Path(path).iterdir() if p.is_dir()]


def try_reuse_bm25_index(repo_name, output_file, reuse_out_path, rank):
    if not reuse_out_path:
        return False

    reuse_dir = osp.join(reuse_out_path, repo_name)
    if not osp.exists(reuse_dir):
        return False

    os.makedirs(osp.dirname(output_file), exist_ok=True)
    shutil.copytree(reuse_dir, output_file, dirs_exist_ok=True)
    print(f'[{rank}] Reused BM25 index for {repo_name}')
    return True


def run(rank, repo_queue, repo_path, out_path,
        download_repo=False, instance_data=None, similarity_top_k=10,
        reuse_out_path=None):
    while True:
        try:
            repo_name = repo_queue.get_nowait()
        except Exception:
            # Queue is empty
            break

        output_file = osp.join(out_path, repo_name)
        if osp.exists(output_file):
            # print(f'[{rank}] {repo_name} already processed, skipping.')
            continue
        if try_reuse_bm25_index(repo_name, output_file, reuse_out_path, rank):
            continue

        if download_repo:
            # get process specific base dir
            repo_base_dir = str(osp.join(repo_path, str(rank)))
            os.makedirs(repo_base_dir, exist_ok=True)
            # clone and check actual repo
            try:
                repo_dir = setup_repo(instance_data=instance_data[repo_name], 
                                      repo_base_dir=repo_base_dir, 
                                      dataset=None)
            except subprocess.CalledProcessError as e:
                print(f'[{rank}] Error checkout commit {repo_name}: {e}')
                continue
        else:
            repo_dir = osp.join(repo_path, repo_name)

        print(f'[{rank}] Start process {repo_name}')
        try:
            retriever = build_code_retriever(repo_dir, persist_path=output_file,
                                         similarity_top_k=similarity_top_k)
            # G = build_graph(repo_dir, global_import=True)
            # with open(output_file, 'wb') as f:
            #     pickle.dump(G, f)
            print(f'[{rank}] Processed {repo_name}')
        except Exception as e:
            print(f'[{rank}] Error processing {repo_name}: {e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="czlll/SWE-bench_Lite")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Local benchmark file (.parquet/.json/.jsonl). If set, it takes priority over --dataset.")
    parser.add_argument("--dataset-alias", type=str, default=None,
                        help="Folder alias used under index_dir when --data-path is set, e.g. Loc-Bench_V1.")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument('--num_processes', type=int, default=30)
    parser.add_argument('--download_repo', action='store_true', 
                        help='Whether to download the codebase to `repo_path` before indexing.')
    parser.add_argument('--repo_path', type=str, default='playground/build_graph', 
                        help='The directory where you plan to pull or have already pulled the codebase.')
    parser.add_argument('--index_dir', type=str, default='index_data', 
                        help='The base directory where the generated graph index will be saved.')
    parser.add_argument('--instance_id_path', type=str, default='', 
                        help='Path to a file containing a list of selected instance IDs.')
    parser.add_argument('--reuse-from-alias', type=str, default='',
                        help='Reuse existing BM25 indexes from another dataset alias before rebuilding.')
    args = parser.parse_args()

    dataset_name = (
        args.dataset_alias
        or (Path(args.data_path).stem if args.data_path else args.dataset.split('/')[-1])
    )
    index_root = args.index_dir
    args.index_dir = f'{index_root}/{dataset_name}/BM25_index/'
    reuse_index_dir = (
        f'{index_root}/{args.reuse_from_alias}/BM25_index/'
        if args.reuse_from_alias else None
    )
    os.makedirs(args.index_dir, exist_ok=True)
        
    # load selected repo instance id and instance_data
    if args.download_repo:
        selected_instance_data = {}
        bench_data = load_benchmark_rows(
            dataset_name=None if args.data_path else args.dataset,
            split=args.split,
            data_path=args.data_path,
        )
        if args.instance_id_path and osp.exists(args.instance_id_path):
            with open(args.instance_id_path, 'r') as f:
                repo_folders = json.loads(f.read())
            for instance in bench_data:
                if instance['instance_id'] in repo_folders:
                    selected_instance_data[instance['instance_id']] = instance
        else:
            repo_folders = []
            for instance in bench_data:
                repo_folders.append(instance['instance_id'])
                selected_instance_data[instance['instance_id']] = instance
    else:
        if args.instance_id_path and osp.exists(args.instance_id_path):
            with open(args.instance_id_path, 'r') as f:
                repo_folders = json.loads(f.read())
        else:
            repo_folders = list_folders(args.repo_path)
        selected_instance_data = None

    os.makedirs(args.repo_path, exist_ok=True)

    # Create a shared queue and add repositories to it
    manager = mp.Manager()
    queue = manager.Queue()
    for repo in repo_folders:
        queue.put(repo)

    start_time = time.time()

    # Start multiprocessing with a global queue
    mp.spawn(
        run,
        nprocs=args.num_processes,
        args=(queue, args.repo_path, args.index_dir,
              args.download_repo, selected_instance_data, 10, reuse_index_dir),
        join=True
    )

    end_time = time.time()
    print(f'Total Execution time = {end_time - start_time:.3f}s')
