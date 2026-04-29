import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import regularizers
import tensorflow.keras.backend as K

# ==== Load dataset ====
DATASET_FOLDER = 'J:/Amazon ML challenge/student_resource/dataset'
train = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'))
test = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))

# Drop image links
train = train.drop(columns=['image_link'], errors='ignore')
test = test.drop(columns=['image_link'], errors='ignore')

# Ensure text column is string
train['catalog_content'] = train['catalog_content'].astype(str)
test['catalog_content'] = test['catalog_content'].astype(str)

# ==== TF-IDF Vectorization ====
tfidf = TfidfVectorizer(
    max_features=5000,        # less features = more generalization
    ngram_range=(1, 2),
    stop_words='english',
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(train['catalog_content'])
X_test_tfidf = tfidf.transform(test['catalog_content'])

y = np.log1p(train['price'].values)

# ==== Split for validation ====
X_tr, X_val, y_tr, y_val = train_test_split(X_train_tfidf, y, test_size=0.1, random_state=42)

# ==== Define SMAPE Metric ====
def smape(y_true, y_pred):
    denominator = (K.abs(y_true) + K.abs(y_pred)) / 2.0
    diff = K.abs(y_true - y_pred) / K.maximum(denominator, K.epsilon())
    return 100 * K.mean(diff)

# ==== Build Model ====
model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train_tfidf.shape[1],),
          kernel_regularizer=regularizers.l2(1e-4)),
    BatchNormalization(),
    Dropout(0.4),

    Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    Dropout(0.3),

    Dense(1)
])

# ==== Compile ====
model.compile(
    optimizer=Adam(learning_rate=5e-4),
    loss='mse',
    metrics=[smape]
)

# ==== Early Stopping ====
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# ==== Train ====
history = model.fit(
    X_tr.toarray(), y_tr,
    validation_data=(X_val.toarray(), y_val),
    epochs=30,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# ==== Predict on Test ====
predictions = model.predict(X_test_tfidf.toarray()).flatten()

# Reverse log transform
predictions = np.expm1(predictions)

# ==== Save Output ====
output = pd.DataFrame({
    'sample_id': test['sample_id'],
    'price': predictions
})
output.to_csv('test_out.csv', index=False)
print("✅ test_out.csv saved successfully (regularized model)")
