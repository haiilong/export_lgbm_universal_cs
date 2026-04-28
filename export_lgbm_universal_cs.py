import argparse

import lightgbm as lgb


# -------------------------
# helpers
# -------------------------
def f64(x):
    return format(float(x), ".17g") + "d"


def flatten(tree, nodes):
    idx = len(nodes)

    if "leaf_value" in tree:
        nodes.append({"leaf": True, "value": float(tree["leaf_value"])})
        return idx

    node = {
        "leaf": False,
        "feature": tree["split_feature"],
        "threshold": float(tree["threshold"]),
        "left": None,
        "right": None,
    }

    nodes.append(node)

    node["left"] = flatten(tree["left_child"], nodes)
    node["right"] = flatten(tree["right_child"], nodes)

    return idx


# -------------------------
# exporter
# -------------------------
def export(model_path, output="Model.cs", class_name="Model"):

    model = lgb.Booster(model_file=model_path)
    dump = model.dump_model()

    trees = dump["tree_info"]

    num_class = int(model.params.get("num_class", 1))
    objective = model.params.get("objective", "")

    # -------------------------
    # detect mode
    # -------------------------
    if num_class > 1:
        mode = "multiclass"
    elif "binary" in objective:
        mode = "binary"
    else:
        mode = "regression"

    nodes = []
    roots = []

    for t in trees:
        roots.append(flatten(t["tree_structure"], nodes))

    feature = []
    threshold = []
    left = []
    right = []
    value = []
    is_leaf = []

    for n in nodes:
        is_leaf.append(1 if n["leaf"] else 0)

        if n["leaf"]:
            feature.append(0)
            threshold.append(0.0)
            left.append(0)
            right.append(0)
            value.append(n["value"])
        else:
            feature.append(n["feature"])
            threshold.append(n["threshold"])
            left.append(n["left"])
            right.append(n["right"])
            value.append(0.0)

    # -------------------------
    # C# output
    # -------------------------
    cs = []
    add = cs.append

    add("using System;")
    add("using System.Runtime.CompilerServices;")
    add("")
    add(f"public static class {class_name}")
    add("{")

    add(f"    private const int TreeCount = {len(trees)};")

    if mode == "multiclass":
        add(f"    private const int NumClasses = {num_class};")
        add(f"    private const int TreesPerClass = TreeCount / NumClasses;")

    add("")

    # arrays
    add(
        "    private static readonly int[] Feature = { "
        + ",".join(map(str, feature))
        + " };"
    )

    add(
        "    private static readonly double[] Threshold = { "
        + ",".join(map(f64, threshold))
        + " };"
    )

    add(
        "    private static readonly int[] Left = { " + ",".join(map(str, left)) + " };"
    )

    add(
        "    private static readonly int[] Right = { "
        + ",".join(map(str, right))
        + " };"
    )

    add(
        "    private static readonly double[] Value = { "
        + ",".join(map(f64, value))
        + " };"
    )

    add(
        "    private static readonly bool[] IsLeaf = { "
        + ",".join(str(bool(x)).lower() for x in is_leaf)
        + " };"
    )

    add(
        "    private static readonly int[] Roots = { "
        + ",".join(map(str, roots))
        + " };"
    )

    add("")

    # -------------------------
    # VM evaluator (shared)
    # -------------------------
    add("""
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Eval(int node, ReadOnlySpan<double> f)
    {
        while (true)
        {
            if (IsLeaf[node])
                return Value[node];

            double v = f[Feature[node]];

            if (double.IsNaN(v) || v <= Threshold[node])
                node = Left[node];
            else
                node = Right[node];
        }
    }
    """)

    # =========================
    # REGRESSION
    # =========================
    if mode == "regression":
        add("""
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double Predict(ReadOnlySpan<double> f)
        {
            double s = 0;

            for (int i = 0; i < TreeCount; i++)
                s += Eval(Roots[i], f);

            return s;
        }
        """)

    # =========================
    # BINARY (SIGMOID)
    # =========================
    elif mode == "binary":
        add("""
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double PredictScore(ReadOnlySpan<double> f)
        {
            double s = 0;

            for (int i = 0; i < TreeCount; i++)
                s += Eval(Roots[i], f);

            return s;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double PredictProbability(ReadOnlySpan<double> f)
        {
            double s = PredictScore(f);

            if (s >= 0)
            {
                double e = Math.Exp(-s);
                return 1.0 / (1.0 + e);
            }
            else
            {
                double e = Math.Exp(s);
                return e / (1.0 + e);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Predict(ReadOnlySpan<double> f)
        {
            return PredictProbability(f) >= 0.5 ? 1 : 0;
        }
        """)

    # =========================
    # MULTICLASS (SOFTMAX)
    # =========================
    else:
        add("""
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double[] Predict(ReadOnlySpan<double> f)
        {
            double[] s = new double[NumClasses];

            for (int c = 0; c < NumClasses; c++)
            {
                int offset = c * TreesPerClass;
                double v = 0;

                for (int i = 0; i < TreesPerClass; i++)
                    v += Eval(Roots[offset + i], f);

                s[c] = v;
            }

            double max = s[0];
            for (int i = 1; i < s.Length; i++)
                if (s[i] > max) max = s[i];

            double sum = 0;
            for (int i = 0; i < s.Length; i++)
            {
                s[i] = Math.Exp(s[i] - max);
                sum += s[i];
            }

            for (int i = 0; i < s.Length; i++)
                s[i] /= sum;

            return s;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int PredictClass(ReadOnlySpan<double> f)
        {
            var p = Predict(f);

            int best = 0;
            for (int i = 1; i < p.Length; i++)
                if (p[i] > p[best])
                    best = i;

            return best;
        }
        """)

    add("}")

    with open(output, "w", encoding="utf-8") as f:
        f.write("\n".join(cs))

    print("Generated:", output)
    print("Mode:", mode)


# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("-o", "--output", default="Model.cs")
    parser.add_argument("-c", "--class-name", default="Model")

    args = parser.parse_args()

    export(args.model_path, args.output, args.class_name)
