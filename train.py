"""统一训练入口：python scripts/train.py --config configs/baseline_test3.yaml"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

# 让 src 包可被导入
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train import run_experiment
from src.utils import make_run_dir
import copy
import numpy as np
import json  # ✅ 用于保存 json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",
                     default="D:\桌面文件\五目标/0 待实现\想要域泛化/1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline/configs/ablation1_wo_augment_yuanshi1.yaml",
                     help="yaml 配置文件路径")
    #ap.add_argument("--config",
    #                default="D:\桌面文件\五目标/0 待实现\想要域泛化/1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline/configs/ablation1_wo_augment_yuanshi2.yaml",
    #                help="yaml 配置文件路径")
    #ap.add_argument("--config",
    #                default="D:\桌面文件\五目标/0 待实现\想要域泛化/1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline/configs/ablation1_wo_augment_yuanshi3.yaml",
    #                help="yaml 配置文件路径")
    ap.add_argument("--exp-name", default=None, help="覆盖配置里的 exp_name")
    # ✅ 新增：接收多个 seed 的参数
    ap.add_argument("--seeds", type=int, nargs='+', default=[42, 520, 1314, 1949, 2026], help="要遍历的随机种子列表")

    args = ap.parse_args()

    cfg_path = Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # ✅ 这里直接使用 args.seeds 即可
    seeds = args.seeds

    # ✅ 新增：用来收集所有 seed 的结果
    all_summaries = []

    # 开始循环遍历种子
    for seed in seeds:
        print(f"\n{'=' * 60}")
        print(f"🚀 开始运行实验, 当前 Seed: {seed}")
        print(f"{'=' * 60}")

        # 深拷贝配置，防止修改互相影响
        cfg = copy.deepcopy(base_cfg)
        cfg["seed"] = seed  # 更新当前循环的种子

        # 动态生成实验名称，带上 seed 后缀，防止输出文件夹重名
        base_exp_name = args.exp_name or cfg.get("exp_name") or cfg_path.stem
        exp_name = f"{base_exp_name}_seed{seed}"

        run_dir = make_run_dir(cfg.get("output_root", "experiments"), exp_name)

        # 配置快照落盘
        shutil.copy(cfg_path, run_dir / "config.yaml")

        # (可选) 把修改了 seed 的配置也存一份
        with open(run_dir / "config_with_seed.yaml", "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True)

        # 调用你的核心训练函数
        summary = run_experiment(cfg, run_dir)

        # ✅ 新增：把当前 seed 的结果存起来
        all_summaries.append({"seed": seed, "summary": summary})

        print("\n========== SUMMARY ==========")
        print(f"Seed             : {seed}")
        print(f"target_domain    : {summary['target_domain']}")
        print(f"target1_MAE  : {summary['target1_mae']}")
        print(f"target2_MAE  : {summary['target2_mae']}")
        print(f"per_object       :")
        for k, v in summary["per_object"].items():
            tag = "★" if v["is_target"] else " "
            print(f"  {tag} {k}: MAE={v['mae']:.4f}  RMSE={v['rmse']:.4f}  score={v['score']:.4f}")
        print(f"run_dir          : {run_dir}")



    # ==========================================================
    # ✅ 新增：所有 Seed 跑完后的集中汇总（Mean ± Std）
    # ==========================================================
    print("\n\n" + "🎉" * 20)
    print("🎉 所有 Seed 实验已完成！以下为最终汇总结果 (Mean ± Std) 🎉")
    print("🎉" * 20)

    if not all_summaries:
        print("⚠️ 没有可用的实验数据。")
        return

    # ✅ 重新初始化最终字典，加上 target_overall
    final_save_dict = {
        "model_name": base_exp_name,
        "target_domain": all_summaries[0]['summary']['target_domain'],
        "per_bearing_stats": {},
        "target_overall": {}
    }

    # 获取所有的轴承名（比如 1-1, 1-2 等）
    bearings = list(all_summaries[0]["summary"]["per_object"].keys())

    # 1. 汇总所有轴承（用于打印展示）
    for b_key in bearings:
        maes, rmses, scores = [], [], []
        is_target = False

        for item in all_summaries:
            obj_metrics = item["summary"]["per_object"].get(b_key)
            if obj_metrics:
                maes.append(obj_metrics["mae"])
                rmses.append(obj_metrics["rmse"])
                scores.append(obj_metrics["score"])
                is_target = obj_metrics["is_target"]

        if len(maes) > 0:
            mae_mean, mae_std = np.mean(maes), np.std(maes, ddof=1) if len(maes) > 1 else 0.0
            rmse_mean, rmse_std = np.mean(rmses), np.std(rmses, ddof=1) if len(rmses) > 1 else 0.0
            score_mean, score_std = np.mean(scores), np.std(scores, ddof=1) if len(scores) > 1 else 0.0

            tag = "★" if is_target else " "
            print(f"{tag} 轴承 {b_key}:")
            print(f"    MAE : {mae_mean:.4f} ± {mae_std:.4f}")
            print(f"    RMSE: {rmse_mean:.4f} ± {rmse_std:.4f}")
            print(f"    score  : {score_mean:.4f} ± {score_std:.4f}")

            final_save_dict["per_bearing_stats"][b_key] = {
                "is_target": is_target,
                "mae_mean": round(mae_mean, 4),
                "mae_std": round(mae_std, 4),
                "rmse_mean": round(rmse_mean, 4),
                "rmse_std": round(rmse_std, 4),
                "score_mean": round(score_mean, 4),
                "score_std": round(score_std, 4)
            }

    # ==========================================================
    # ✅ 核心修改：单独提取并保存 每个目标轴承 的原始 5 个数据（包含 MAE, RMSE, Score）
    # ==========================================================
    target_keys = all_summaries[0]["summary"].get("target_keys", [])

    if target_keys:
        print(f"\n🏆 目标域 (Target domain={all_summaries[0]['summary']['target_domain']}) 独立轴承最终表现:")

        for t_key in target_keys:
            # 初始化三个指标的列表
            t_maes, t_rmses, t_scores = [], [], []

            for item in all_summaries:
                if "per_object" in item["summary"] and t_key in item["summary"]["per_object"]:
                    obj = item["summary"]["per_object"][t_key]
                    t_maes.append(obj["mae"])
                    t_rmses.append(obj["rmse"])
                    t_scores.append(obj["score"])

            if len(t_maes) > 0:
                # 分别计算均值和标准差
                t_mae_mean, t_mae_std = np.mean(t_maes), np.std(t_maes, ddof=1) if len(t_maes) > 1 else 0.0
                t_rmse_mean, t_rmse_std = np.mean(t_rmses), np.std(t_rmses, ddof=1) if len(t_rmses) > 1 else 0.0
                t_score_mean, t_score_std = np.mean(t_scores), np.std(t_scores, ddof=1) if len(t_scores) > 1 else 0.0

                print(
                    f"    ★ 轴承 {t_key}: MAE={t_mae_mean:.4f}±{t_mae_std:.4f}, RMSE={t_rmse_mean:.4f}±{t_rmse_std:.4f}, Score={t_score_mean:.4f}±{t_score_std:.4f}")
                # ✅ 存入字典，将三个指标的原始数据全部保存
                final_save_dict["target_overall"][t_key] = {
                    "mean_mae": round(t_mae_mean, 4),
                    "std_mae": round(t_mae_std, 4),
                    "raw_maes": t_maes,
                    "mean_rmse": round(t_rmse_mean, 4),
                    "std_rmse": round(t_rmse_std, 4),
                    "raw_rmses": t_rmses,
                    "mean_score": round(t_score_mean, 4),
                    "std_score": round(t_score_std, 4),
                    "raw_scores": t_scores
                }
    print("=" * 60 + "\n")

    # ==========================================================
    # ✅ 保存到本地文件
    # ==========================================================
    output_root = Path(base_cfg.get("output_root", "experiments"))
    save_path_json = output_root / f"{base_exp_name}_0summary.json"

    with open(save_path_json, "w", encoding="utf-8") as f:
        json.dump(final_save_dict, f, indent=4, ensure_ascii=False)

    print(f"💾 所有结果已自动保存至: {save_path_json}")
    print("💡 提示：做显著性检验时，直接读取这个 JSON 文件中的 'target_overall' 即可。")

if __name__ == "__main__":
    main()