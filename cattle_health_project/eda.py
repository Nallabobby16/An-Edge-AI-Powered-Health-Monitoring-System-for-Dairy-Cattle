import matplotlib.pyplot as plt
import seaborn as sns

from utils import (
    DISPLAY_FEATURES,
    FEATURE_COLUMNS,
    OUTPUT_DIR,
    TARGET_COLUMN,
    clean_dataset,
    ensure_directories,
    load_dataset,
)


def save_class_distribution(df):
    plt.figure(figsize=(8, 5))
    order = df[TARGET_COLUMN].value_counts().index
    sns.countplot(data=df, x=TARGET_COLUMN, order=order, hue=TARGET_COLUMN, palette="Set2", legend=False)
    plt.title("Cattle Health Status Distribution")
    plt.xlabel("Health Status")
    plt.ylabel("Count")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close()


def save_feature_distributions(df):
    readable = df.rename(columns=DISPLAY_FEATURES)
    feature_names = [DISPLAY_FEATURES[column] for column in FEATURE_COLUMNS]

    axes = readable[feature_names].hist(figsize=(11, 8), bins=25, color="#4c78a8", edgecolor="white")
    for axis in axes.ravel():
        axis.set_title(axis.get_title(), fontsize=10)
    plt.suptitle("Feature Distributions", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=150)
    plt.close()


def save_correlation_heatmap(df):
    plt.figure(figsize=(8, 6))
    corr = df[FEATURE_COLUMNS].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="vlag", center=0, linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def run_eda():
    ensure_directories()
    df = clean_dataset(load_dataset())

    print("Dataset shape:", df.shape)
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nClass distribution:")
    print(df[TARGET_COLUMN].value_counts())
    print("\nFeature summary:")
    print(df[FEATURE_COLUMNS].describe())

    save_class_distribution(df)
    save_feature_distributions(df)
    save_correlation_heatmap(df)
    print(f"\nEDA plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_eda()
