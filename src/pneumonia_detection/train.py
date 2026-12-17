import argparse
from pathlib import Path
import tensorflow as tf
from .config import load_config
from .data import build_dataset, calculate_class_weights
from .models import build_cnn, build_vgg16
from .utils import set_seed, timestamp, write_json

def train(config_path, data_dir, model_name="cnn", output_dir="artifacts"):
    cfg = load_config(config_path); set_seed(int(cfg["seed"]))
    size = (int(cfg["image"]["height"]), int(cfg["image"]["width"]))
    batch = int(cfg["training"]["batch_size"])
    train_ds, labels, _ = build_dataset(Path(data_dir)/"train", size, batch, True, cfg["seed"])
    val_ds, _, _ = build_dataset(Path(data_dir)/"val", size, batch)
    aug = cfg["augmentation"]
    if aug.get("enabled", True):
        augment = tf.keras.Sequential([
            tf.keras.layers.RandomRotation(aug.get("rotation", .05)),
            tf.keras.layers.RandomZoom(aug.get("zoom", .1)),
            tf.keras.layers.RandomContrast(aug.get("contrast", .1))])
        train_ds = train_ds.map(lambda x,y: (augment(x, training=True),y),
                                num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    mc = cfg["models"].get(model_name, {})
    if model_name == "cnn":
        model = build_cnn((size[0],size[1],1), mc.get("dropout",.35),
                          tuple(mc.get("filters",[32,64,128])))
    elif model_name == "vgg16":
        model = build_vgg16((size[0],size[1],1), mc.get("dropout",.4))
    else:
        raise ValueError("model_name must be cnn or vgg16")
    run_id = timestamp(); run_dir = Path(output_dir)/model_name/run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["training"]["learning_rate"]),
        loss="binary_crossentropy", metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="roc_auc"), tf.keras.metrics.AUC(name="pr_auc",curve="PR")])
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(run_dir/"best.keras", monitor="val_roc_auc",
                                           mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_roc_auc", mode="max",
            patience=cfg["training"]["early_stopping_patience"], restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.2,
            patience=cfg["training"]["reduce_lr_patience"], min_lr=1e-7),
        tf.keras.callbacks.CSVLogger(run_dir/"training_log.csv")]
    weights = calculate_class_weights(labels) if cfg["training"].get("class_weight",True) else None
    history = model.fit(train_ds, validation_data=val_ds,
        epochs=int(cfg["training"]["epochs"]), callbacks=callbacks, class_weight=weights)
    model.save(run_dir/"last.keras")
    write_json({"model":model_name,"run_id":run_id,"config":cfg,
        "epochs_completed":len(history.history["loss"]),"class_weight":weights},
        run_dir/"run_metadata.json")
    return run_dir

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/default.yaml")
    p.add_argument("--data-dir",default="data/processed")
    p.add_argument("--model",choices=["cnn","vgg16"],default="cnn")
    p.add_argument("--output-dir",default="artifacts")
    a=p.parse_args(); print(train(a.config,a.data_dir,a.model,a.output_dir))

if __name__=="__main__": main()
