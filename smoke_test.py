import json

from rl_engine import registry


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    meta = registry.meta()
    check(len(meta["algorithms"]) == 4, "expected 4 algorithms")
    check(len(meta["environments"]) == 2, "expected 2 environments")

    for algo_id, info in registry.ALGORITHMS.items():
        for env_id in info["envs"]:
            result = registry.run(algo_id, env_id, {})
            check("summary" in result, f"{algo_id}/{env_id} missing summary")
            check("chart" in result, f"{algo_id}/{env_id} missing chart")
            check("algorithm_meta" in result, f"{algo_id}/{env_id} missing algorithm meta")
            check("environment_meta" in result, f"{algo_id}/{env_id} missing environment meta")
            json.dumps(result, allow_nan=False)
            print(f"OK  {algo_id:18s} {env_id:16s}")

    puzzle = registry.run("value_iteration", "image_puzzle", {}, env_config={"rows": 2, "cols": 3, "scramble_steps": 5})
    check(puzzle["kind"] == "puzzle", "image_puzzle should return kind='puzzle'")
    check(puzzle["reached_goal"] is True, "Value Iteration should solve image_puzzle")
    check(len(puzzle["solve_trace"]) >= 1, "image_puzzle should include solve_trace")

    puzzle3 = registry.run("value_iteration", "image_puzzle", {}, env_config={"rows": 3, "cols": 3, "scramble_steps": 8})
    check(puzzle3["kind"] == "puzzle", "3x3 image_puzzle should return kind='puzzle'")
    check(puzzle3["reached_goal"] is True, "Value Iteration should solve 3x3 image_puzzle")

    vmaze = registry.run("q_learning", "vision_maze", {"episodes": 800}, env_config={"grid": ["S...", ".H..", "..H.", "...G"]})
    check(vmaze["kind"] == "grid", "vision_maze should return kind='grid'")
    check(vmaze["reached_goal"] is True, "Q-learning should solve vision_maze without hitting holes")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
