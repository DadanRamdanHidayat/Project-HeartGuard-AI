import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, callbacks

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
DATA_PATH   = os.path.join('data', 'heart.csv')
MODEL_DIR   = 'model'
MODEL_PATH  = os.path.join(MODEL_DIR, 'model.keras')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

RANDOM_SEED   = 42
TEST_SIZE     = 0.2
EPOCHS        = 100
BATCH_SIZE    = 32
LEARNING_RATE = 0.001

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ══════════════════════════════════════════════════════════════
#  1. LOAD DATA
# ══════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  HeartGuard AI — MLP Training Pipeline")
print("="*55)

print("\n[1/6] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"      Shape   : {df.shape}")
print(f"      Columns : {list(df.columns)}")

missing = df.isnull().sum()
if missing.any():
    print(f"      ⚠ Missing values:\n{missing[missing > 0]}")
else:
    print("      ✓ No missing values")

# ══════════════════════════════════════════════════════════════
#  2. PREPROCESSING
# ══════════════════════════════════════════════════════════════
print("\n[2/6] Preprocessing...")

FEATURE_COLS = [
    'Age',
    'Sex',
    'ChestPainType',
    'RestingBP',
    'Cholesterol',
    'FastingBS',
    'RestingECG',
    'MaxHR',
    'ExerciseAngina',
    'Oldpeak',
    'ST_Slope'
]

TARGET_COL = 'HeartDisease'

# Target jadi binary
df[TARGET_COL] = (df[TARGET_COL] > 0).astype(int)

# Ambil fitur & target
X = df[FEATURE_COLS]
y = df[TARGET_COL].values.astype(np.float32)

# Encoding kolom kategorikal
X = pd.get_dummies(X, drop_first=True)

# Convert ke float
X = X.astype(np.float32).values

n_pos = int(y.sum())
n_neg = int(len(y) - n_pos)

print(f"      Total fitur setelah encoding : {X.shape[1]}")
print(f"      Sehat   : {n_neg} sampel")
print(f"      Berisiko: {n_pos} sampel")

# ══════════════════════════════════════════════════════════════
#  3. SPLIT & SCALE
# ══════════════════════════════════════════════════════════════
print("\n[3/6] Splitting & scaling...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(scaler, SCALER_PATH)

print(f"      Train   : {X_train.shape}")
print(f"      Test    : {X_test.shape}")
print(f"      ✓ Scaler disimpan → {SCALER_PATH}")

# ══════════════════════════════════════════════════════════════
#  4. BUILD MODEL MLP
# ══════════════════════════════════════════════════════════════
print("\n[4/6] Membangun arsitektur MLP...")

def build_model(input_dim: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_dim,), name='input')

    # Hidden layer 1
    x = layers.Dense(64, name='dense_1')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.3)(x)

    # Hidden layer 2
    x = layers.Dense(32, name='dense_2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.3)(x)

    # Hidden layer 3
    x = layers.Dense(16, activation='relu', name='dense_3')(x)
    x = layers.Dropout(0.2)(x)

    # Output
    output = layers.Dense(1, activation='sigmoid', name='output')(x)

    return tf.keras.Model(inputs=inputs, outputs=output, name='HeartGuard_MLP')

model = build_model(input_dim=X_train.shape[1])
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
    ]
)

# ══════════════════════════════════════════════════════════════
#  5. TRAINING
# ══════════════════════════════════════════════════════════════
print("\n[5/6] Training model...")

cb_list = [
    # Stop jika val_loss tidak membaik selama 15 epoch
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    # Kurangi learning rate jika val_loss stagnan
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=1e-6,
        verbose=1
    ),
    # Simpan checkpoint model terbaik (berdasarkan val_auc)
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_auc',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
]

history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=cb_list,
    verbose=1
)

# ══════════════════════════════════════════════════════════════
#  6. EVALUASI
# ══════════════════════════════════════════════════════════════
print("\n[6/6] Evaluasi pada test set...")

# Load model terbaik dari checkpoint
model = tf.keras.models.load_model(MODEL_PATH)

loss, acc, auc, prec, rec = model.evaluate(X_test, y_test, verbose=0)

print("\n  ┌─────────────────────────────────┐")
print(f"  │  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)      │")
print(f"  │  AUC       : {auc:.4f}               │")
print(f"  │  Precision : {prec:.4f}               │")
print(f"  │  Recall    : {rec:.4f}               │")
print(f"  │  Loss      : {loss:.4f}               │")
print("  └─────────────────────────────────┘")

y_pred_prob = model.predict(X_test, verbose=0).flatten()
y_pred      = (y_pred_prob >= 0.5).astype(int)

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Sehat (0)', 'Berisiko (1)']))

cm = confusion_matrix(y_test, y_pred)
print("  Confusion Matrix:")
print(f"              Pred Sehat  Pred Berisiko")
print(f"  Real Sehat  :   {cm[0,0]:>4}         {cm[0,1]:>4}")
print(f"  Real Berisiko:  {cm[1,0]:>4}         {cm[1,1]:>4}")

# ══════════════════════════════════════════════════════════════
#  PLOT TRAINING HISTORY
# ══════════════════════════════════════════════════════════════
print("\n  Menyimpan plot training history...")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('HeartGuard MLP — Training History', fontsize=13, fontweight='bold')

# Accuracy
axes[0].plot(history.history['accuracy'],     label='Train', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val',   linewidth=2, linestyle='--')
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'],     label='Train', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val',   linewidth=2, linestyle='--')
axes[1].set_title('Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# AUC
axes[2].plot(history.history['auc'],     label='Train', linewidth=2, color='green')
axes[2].plot(history.history['val_auc'], label='Val',   linewidth=2, linestyle='--', color='orange')
axes[2].set_title('AUC')
axes[2].set_xlabel('Epoch')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(MODEL_DIR, 'training_history.png')
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close()

# ══════════════════════════════════════════════════════════════
#  SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  ✅ Training selesai!")
print(f"  📦 Model  → {MODEL_PATH}")
print(f"  📦 Scaler → {SCALER_PATH}")
print(f"  📊 Plot   → {plot_path}")
print("="*55 + "\n")