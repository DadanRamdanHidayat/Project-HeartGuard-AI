import os
import numpy as np
import joblib
import tensorflow as tf
from flask import Flask, render_template, request, jsonify

# ══════════════════════════════════════════════════════════════
#  INIT FLASK
# ══════════════════════════════════════════════════════════════
app = Flask(__name__)

# ══════════════════════════════════════════════════════════════
#  LOAD MODEL & SCALER (sekali saat startup)
# ══════════════════════════════════════════════════════════════
MODEL_PATH  = os.path.join('model', 'model.keras')
SCALER_PATH = os.path.join('model', 'scaler.pkl')

print("\n" + "="*50)
print("  HeartGuard AI — Flask Server")
print("="*50)

try:
    model  = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"  ✅ Model  loaded → {MODEL_PATH}")
    print(f"  ✅ Scaler loaded → {SCALER_PATH}")
except Exception as e:
    model  = None
    scaler = None
    print(f"  ⚠  Model/Scaler belum ada: {e}")
    print("     Jalankan `python train.py` terlebih dahulu.")

print("="*50 + "\n")

# ══════════════════════════════════════════════════════════════
#  URUTAN FITUR — hasil get_dummies(drop_first=True) dari heart.csv
#  Dicek langsung dari CSV:
#  ['Age','RestingBP','Cholesterol','FastingBS','MaxHR','Oldpeak',
#   'Sex_M',
#   'ChestPainType_ATA','ChestPainType_NAP','ChestPainType_TA',
#   'RestingECG_Normal','RestingECG_ST',
#   'ExerciseAngina_Y',
#   'ST_Slope_Flat','ST_Slope_Up']
#
#  Reference categories (di-drop):
#  - Sex       : F
#  - ChestPain : ASY   ← bukan ATA!
#  - RestingECG: LVH 
#  - ExAngina  : N
#  - ST_Slope  : Down
# ══════════════════════════════════════════════════════════════
FEATURE_COLS = [
    'Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak',
    'Sex_M',
    'ChestPainType_ATA', 'ChestPainType_NAP', 'ChestPainType_TA',
    'RestingECG_Normal', 'RestingECG_ST',
    'ExerciseAngina_Y',
    'ST_Slope_Flat', 'ST_Slope_Up'
]

# ══════════════════════════════════════════════════════════════
#  PAGES
# ══════════════════════════════════════════════════════════════
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/insight')
def insight():
    return render_template('insight.html')

@app.route('/prediction')
def prediction():
    return render_template('prediction.html')

@app.route('/about')
def about():
    return render_template('about.html')

# ══════════════════════════════════════════════════════════════
#  API — PREDIKSI
# ══════════════════════════════════════════════════════════════
@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'status': 'error', 'message': 'Model belum tersedia.'}), 503

    try:
        data = request.get_json(force=True)

        # ── Ambil nilai dari form ────────────────────────────
        age         = float(data['age'])
        resting_bp  = float(data['restingBP'])
        cholesterol = float(data['cholesterol'])
        fasting_bs  = float(data['fastingBS'])
        max_hr      = float(data['maxHR'])
        oldpeak     = float(data['oldpeak'])
        sex         = data['sex']           # 'M' atau 'F'
        cp_type     = data['cp']            # 'ATA','NAP','ASY','TA'
        resting_ecg = data['restingECG']   # 'Normal','ST','LVH'
        exang       = data['exang']         # 'Y' atau 'N'
        st_slope    = data['stSlope']       # 'Up','Flat','Down'

        # ── Validasi range ───────────────────────────────────
        if not (1 <= age <= 120):
            raise ValueError("Usia harus 1–120")
        if not (60 <= resting_bp <= 250):
            raise ValueError("Tekanan darah harus 60–250")
        if not (0 <= cholesterol <= 700):
            raise ValueError("Kolesterol harus 0–700")
        if not (40 <= max_hr <= 250):
            raise ValueError("Max HR harus 40–250")
        if not (0 <= oldpeak <= 6):
            raise ValueError("Oldpeak harus 0–6")

        # ── Encoding manual sesuai get_dummies(drop_first=True) ──
        # Sex → drop F, sisa: Sex_M
        sex_M = 1.0 if sex == 'M' else 0.0

        # ChestPainType → drop ASY (reference), sisa: ATA, NAP, TA
        cp_ATA = 1.0 if cp_type == 'ATA' else 0.0
        cp_NAP = 1.0 if cp_type == 'NAP' else 0.0
        cp_TA  = 1.0 if cp_type == 'TA'  else 0.0
        # Kalau cp_type == 'ASY' → cp_ATA=0, cp_NAP=0, cp_TA=0

        # RestingECG → drop LVH (reference), sisa: Normal, ST
        ecg_Normal = 1.0 if resting_ecg == 'Normal' else 0.0
        ecg_ST     = 1.0 if resting_ecg == 'ST'     else 0.0

        # ExerciseAngina → drop N (reference), sisa: Y
        exang_Y = 1.0 if exang == 'Y' else 0.0

        # ST_Slope → drop Down (reference), sisa: Flat, Up
        slope_Flat = 1.0 if st_slope == 'Flat' else 0.0
        slope_Up   = 1.0 if st_slope == 'Up'   else 0.0

        # ── Susun fitur — urutan HARUS sama persis dengan training ──
        features = np.array([[
            age, resting_bp, cholesterol, fasting_bs, max_hr, oldpeak,
            sex_M,
            cp_ATA, cp_NAP, cp_TA,
            ecg_Normal, ecg_ST,
            exang_Y,
            slope_Flat, slope_Up
        ]], dtype=np.float32)

        # ── Prediksi ─────────────────────────────────────────
        features_scaled = scaler.transform(features)
        prob  = float(model.predict(features_scaled, verbose=0)[0][0])
        prob  = round(prob, 4)
        level = 'low' if prob < 0.35 else 'moderate' if prob < 0.65 else 'high'

        # ── Faktor kontributor ────────────────────────────────
        contributors = []

        age_imp = max(0, (age - 40) * 0.018)
        if age_imp > 0.05:
            contributors.append({'factor': 'Usia', 'impact': round(age_imp, 4)})

        if sex == 'M':
            contributors.append({'factor': 'Jenis Kelamin (Pria)', 'impact': 0.12})

        cp_imp_map = {'ASY': 0.45, 'TA': 0.22, 'NAP': 0.18, 'ATA': 0.05}
        cp_imp = cp_imp_map.get(cp_type, 0)
        if cp_imp > 0.1:
            contributors.append({'factor': 'Chest Pain Type', 'impact': cp_imp})

        bp_imp = max(0, (resting_bp - 120) * 0.005)
        if bp_imp > 0.05:
            contributors.append({'factor': 'Tekanan Darah Tinggi', 'impact': round(bp_imp, 4)})

        chol_imp = max(0, (cholesterol - 200) * 0.0015)
        if chol_imp > 0.05:
            contributors.append({'factor': 'Kolesterol Tinggi', 'impact': round(chol_imp, 4)})

        if fasting_bs == 1:
            contributors.append({'factor': 'Gula Darah Puasa Tinggi', 'impact': 0.08})

        if resting_ecg != 'Normal':
            contributors.append({'factor': 'ECG Abnormal', 'impact': 0.07})

        expected_max = 220 - age
        hr_imp = max(0, (expected_max - max_hr) / expected_max) * 0.35
        if hr_imp > 0.05:
            contributors.append({'factor': 'Detak Jantung Maksimum Rendah', 'impact': round(hr_imp, 4)})

        if exang == 'Y':
            contributors.append({'factor': 'Exercise Induced Angina', 'impact': 0.18})

        st_imp = oldpeak * 0.08
        if st_imp > 0.1:
            contributors.append({'factor': 'ST Depression (Oldpeak)', 'impact': round(st_imp, 4)})

        if st_slope == 'Flat':
            contributors.append({'factor': 'ST Slope Flat', 'impact': 0.10})
        elif st_slope == 'Down':
            contributors.append({'factor': 'ST Slope Down', 'impact': 0.15})

        contributors = sorted(contributors, key=lambda x: x['impact'], reverse=True)[:4]

        return jsonify({
            'status':       'ok',
            'probability':  prob,
            'level':        level,
            'contributors': contributors
        })

    except ValueError as ve:
        return jsonify({'status': 'error', 'message': str(ve)}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Server error: {str(e)}'}), 500


# ══════════════════════════════════════════════════════════════
#  API — STATUS
# ══════════════════════════════════════════════════════════════
@app.route('/api/status')
def status():
    return jsonify({
        'status':        'ok',
        'model_loaded':  model is not None,
        'scaler_loaded': scaler is not None,
        'features':      FEATURE_COLS,
        'n_features':    len(FEATURE_COLS),
    })


# ══════════════════════════════════════════════════════════════
#  RUN
# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)