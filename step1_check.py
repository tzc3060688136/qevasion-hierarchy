from datasets import load_dataset

dataset = load_dataset("ailsntua/QEvasion")

for split in dataset:
    data = dataset[split]

    print("\n======", split, "======")
    print("样本数：", len(data))
    print("字段：", data.column_names)
    print("字段类型：", data.features)

    for name in ["clarity_label", "evasion_label", "label"]:
        if name in data.column_names:
            print("\n", name, "的取值：")
            print(data.to_pandas()[name].value_counts(dropna=False))

    print("\n第一条样本：")
    print(data[0])