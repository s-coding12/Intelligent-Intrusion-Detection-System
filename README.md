import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, auc, roc_curve

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Conv1D, TimeDistributed
from tensorflow.keras.optimizers import Adam 

TrainData = pd.read_csv('/content/drive/MyDrive/Dataset project2/UNSW_NB15_training-set.csv')
TestData = pd.read_csv('/content/drive/MyDrive/Dataset project2/UNSW_NB15_testing-set.csv')



# Separate features and labels
X_train = TrainData.drop('label', axis=1)                   # axis=1 to drop column, if = 0 it will drop row
y_train = TrainData['label']

X_test = TestData.drop('label', axis=1)
y_test = TestData['label']

# Encode categorical columns
categorical_cols = X_train.select_dtypes(include=['object']).columns
for col in categorical_cols:
    le = LabelEncoder()
    # Fit the encoder on the combined unique values from both train and test data
    le.fit(pd.concat([X_train[col], X_test[col]], axis=0).unique())
    X_train[col] = le.transform(X_train[col])                  # Apply transform after fitting on combined data
    X_test[col] = le.transform(X_test[col])                # Apply transform using the same fit


# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)     # computes the mean and standard deviation & subtracts the mean and divides by standard deviation for each column.
X_test_scaled = scaler.transform(X_test)          # use train stats to scale test data.

# Filter only normal flows for training
X_train_normal = X_train_scaled[y_train == 0]

print("Training normal samples:", X_train_normal.shape)
print("Total training samples:", X_train_scaled.shape)
print("Testing samples:", X_test_scaled.shape)


X_train_normal_seq, X_val_normal_seq = train_test_split(X_train_normal, test_size=0.2, random_state=42)

seq_length=10
def create_sequences(data, seq_length):
    sequences = []
    for i in range(len(data) - seq_length + 1):
        seq = data[i:i+seq_length]
        sequences.append(seq)
    return np.array(sequences)                  # convert the sequence list created to array Resulting shape: (num_sequences, seq_length, num_features).

    
# Training sequences
X_train_seq = create_sequences(X_train_normal_seq,seq_length)
print("Training sequences shape:", X_train_seq.shape)

# Validation sequences
X_val_seq = create_sequences(X_val_normal_seq, seq_length)
print("Validation sequences shape:", X_val_seq.shape)


X_test_seq = create_sequences(X_test_scaled, seq_length)

# Align test labels with sequences
y_test_seq = y_test[seq_length-1:].values  #because the first sequence starts at row 0 but ends at row seq_length-1.
print("Testing sequences shape:", X_test_seq.shape)
print("Testing labels shape:", y_test_seq.shape)


num_features = X_train_seq.shape[2]  # 44 features
seq_length = X_train_seq.shape[1]    # 10 timesteps
encoded_vector = 64                           # vector length after encoding

inputs = Input(shape=(seq_length, num_features))


# CNN layer to extract spatial correlations
x = Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(inputs)

# LSTM encoder
encoded = LSTM(encoded_vector, activation='relu', return_sequences=False)(x)

# Decoder
x = LSTM(encoded_vector, activation='relu', return_sequences=True)(x)
x = TimeDistributed(Dense(num_features))(x)            # reconstruct each timestep


# Define model
autoencoder = Model(inputs, x)
autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=3, 
    restore_best_weights=True,                         # ensures best model kept, not the last one
    verbose=1
)

autoencoder.summary()

print("Training with early stopping...")
Logs_train = autoencoder.fit(
    X_train_seq, X_train_seq,
    validation_data=(X_val_seq, X_val_seq),
    epochs=40,
    batch_size=64,
    callbacks=[early_stop],  # Add this line
    verbose=1
)

# Reconstruct sequences from test set
X_test_pred = autoencoder.predict(X_test_seq)
print("Reconstructed test sequences shape:", X_test_pred.shape)


# Compute MSE for each sequence
mse = np.mean(np.square(X_test_seq - X_test_pred), axis=(1,2))
print("MSE shape:", mse.shape)


# Reconstruct training sequences
X_train_pred = autoencoder.predict(X_train_seq)
train_mse = np.mean(np.square(X_train_seq - X_train_pred), axis=(1,2))

# Threshold = mean + 3*std
threshold = np.mean(train_mse) + 3 * np.std(train_mse)
print("Anomaly detection threshold:", threshold)


y_pred_seq = (mse > threshold).astype(int)  # 1 = anomaly, 0 = normal


accuracy = accuracy_score(y_test_seq, y_pred_seq)
cm =  confusion_matrix(y_test_seq, y_pred_seq)


if cm.shape == (2, 2):                            # just for checking 
    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall    = tp / (tp + fn) if (tp + fn) else 0
    f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0
else:
    tn = fp = fn = tp = 0
    precision = recall = f1 = 0



print("\n=== EVALUATION RESULTS ===")
print("Confusion Matrix:\n ", cm)
print(f"\nAccuracy:    { accuracy_score(y_test_seq, y_pred_seq)}    = {accuracy:.4f}    which is: ({accuracy*100:.2f}%)")
print(f"Precision:   {precision_score(y_test_seq, y_pred_seq)}    = {precision:.4f}   which is: ({precision*100:.2f}%)")
print(f"Recall:   {recall_score(y_test_seq, y_pred_seq)}         = {recall:.4f}    which is: ({recall*100:.2f}%)")
print(f"F1-Score:   { f1_score(y_test_seq, y_pred_seq)}    = {f1:.4f}    which is: ({f1*100:.2f}%)")


metrics = [accuracy, precision, recall, f1]
names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

plt.figure(figsize=(20, 4))

plt.subplot(1, 3, 1)
plt.plot(names, metrics, marker='o', linewidth=1)
plt.ylim(0,1)
plt.title("Performance Overview", fontsize=12, weight='bold')

for i, v in enumerate(metrics):
    plt.text(i, v + 0.03, f"{v:.3f}", ha='center')

plt.grid(alpha=0.3)


plt.subplot(1, 3, 2)
plt.plot(Logs_train.history['loss'], label='Train Loss', color='blue', linewidth=2)
plt.plot(Logs_train.history['val_loss'], label='Validation Loss', color='orange', linewidth=2)
plt.title('Train vs Validation Loss', fontsize=12)
plt.xlabel('Epochs', fontsize=8)
plt.ylabel('MSE Loss', fontsize=8)
plt.legend()
plt.grid(alpha=0.3)

# Calculate metrics

plt.figure(figsize=(20,4))

plt.subplot(1, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='magma',  # CHANGE COLOR HERE
            cbar=True, linewidths=1, linecolor='black')
plt.title('Confusion Matrix', fontsize=10)
plt.ylabel('Actual', fontsize=8)
plt.xlabel('Predicted', fontsize=8)
plt.xticks([0.5,1.5], ['Normal', 'Attack'])
plt.yticks([0.5,1.5], ['Normal', 'Attack'], rotation=0)


# Get model predictions
test_reconstructions = autoencoder.predict(X_test_seq)

# Compute reconstruction error for each sequence
test_errors = np.mean(np.mean((X_test_seq - test_reconstructions) ** 2, axis=2), axis=1)

fpr, tpr, thresholds = roc_curve(y_test_seq, test_errors)

# Compute AUC
roc_auc = auc(fpr, tpr)

plt.subplot(1, 3, 2)

plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], 'k--', label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Intrusion Detection")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()

# finished :)




