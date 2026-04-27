from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from skimage.transform import resize
from skimage.io import imread
from skimage.feature import hog
from skimage.color import rgb2gray
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

TRAIN_PATH = r'C:\test Data Science\trainingData'
TEST_PATH = r'C:\test Data Science\testData'

BASE_IMG_SIZE = (100, 100)
BASE_HOG_PARAMS = {
    'orientations': 9,
    'pixels_per_cell': (8, 8),
    'cells_per_block': (2, 2),
    'block_norm': 'L2-Hys',
    'feature_vector': True,
}

HOG_SEARCH_SPACE = [
    ((100, 100), {
        'orientations': 9,
        'pixels_per_cell': (8, 8),
        'cells_per_block': (2, 2),
        'block_norm': 'L2-Hys',
        'feature_vector': True,
    }),
    ((128, 128), {
        'orientations': 9,
        'pixels_per_cell': (8, 8),
        'cells_per_block': (2, 2),
        'block_norm': 'L2-Hys',
        'feature_vector': True,
    }),
    ((128, 128), {
        'orientations': 12,
        'pixels_per_cell': (8, 8),
        'cells_per_block': (2, 2),
        'block_norm': 'L2-Hys',
        'feature_vector': True,
    }),
]

LABEL_MAP = {
    'positive': 'Good',
    'happy': 'Good',
    'good': 'Good',
    'negative': 'Bad',
    'sad': 'Bad',
    'angry': 'Bad',
    'bad': 'Bad',
    'neutral': 'Neutral',
}


def normalize_label(raw_label):
    return LABEL_MAP.get(str(raw_label).strip().lower(), str(raw_label).strip())

def extract_hog_features(img_matrix, img_size=BASE_IMG_SIZE, hog_params=BASE_HOG_PARAMS):
    """Resize image and convert to a 1D HOG descriptor."""
    img_resized = resize(img_matrix, img_size, anti_aliasing=True)
    if img_resized.ndim == 3:
        gray_img = rgb2gray(img_resized)
    else:
        gray_img = img_resized
    return hog(gray_img, **hog_params)


def load_dataset_with_hog(dataset_path, img_size=BASE_IMG_SIZE, hog_params=BASE_HOG_PARAMS):
    """Load all images in a dataset folder and build HOG features + labels."""
    feature_data = []
    category = []
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}

    for img in sorted(os.listdir(dataset_path)):
        full_path = os.path.join(dataset_path, img)
        _, ext = os.path.splitext(img)
        if not os.path.isfile(full_path) or ext.lower() not in valid_exts:
            continue

        img_matrix = imread(full_path)
        feature_data.append(extract_hog_features(img_matrix, img_size=img_size, hog_params=hog_params))
        category.append(normalize_label(img.split('_')[0]))

    if not feature_data:
        raise ValueError(f'No valid image files found in: {dataset_path}')

    print(f'Loaded {len(feature_data)} images with HOG preprocessing')
    return np.asarray(feature_data), np.asarray(category)


def select_best_hog_settings(training_path):
    """Pick a HOG configuration using cross-validated SVM accuracy on the training folder only."""
    best_img_size = BASE_IMG_SIZE
    best_hog_params = BASE_HOG_PARAMS
    best_score = -np.inf

    for img_size, hog_params in HOG_SEARCH_SPACE:
        features, labels = load_dataset_with_hog(training_path, img_size=img_size, hog_params=hog_params)
        candidate_model = make_pipeline(
            StandardScaler(),
            SVC(C=10, kernel='rbf', gamma='scale', probability=True, random_state=0),
        )
        scores = cross_validate(
            candidate_model,
            features,
            labels,
            cv=3,
            scoring='f1_weighted',
            n_jobs=-1,
        )
        mean_score = scores['test_score'].mean()
        print(f'HOG candidate {img_size} / orientations={hog_params["orientations"]}: weighted F1 = {mean_score:.3f}')

        if mean_score > best_score:
            best_score = mean_score
            best_img_size = img_size
            best_hog_params = hog_params

    print(f'Selected HOG settings: size={best_img_size}, orientations={best_hog_params["orientations"]}')
    return best_img_size, best_hog_params


SELECTED_IMG_SIZE, SELECTED_HOG_PARAMS = select_best_hog_settings(TRAIN_PATH)

TRAIN_X, TRAIN_Y = load_dataset_with_hog(TRAIN_PATH, img_size=SELECTED_IMG_SIZE, hog_params=SELECTED_HOG_PARAMS)
TEST_X, TEST_Y = load_dataset_with_hog(TEST_PATH, img_size=SELECTED_IMG_SIZE, hog_params=SELECTED_HOG_PARAMS)
Category = sorted(list(set(TRAIN_Y.tolist()) | set(TEST_Y.tolist())))
Category_set = Category


def find_best_knn_k(x_data, y_data):
    model = KNeighborsClassifier()
    k_values = np.arange(1, 41, 2)
    param = {'n_neighbors': k_values}
    model_grid = GridSearchCV(model, param, cv=3, n_jobs=-1)
    model_grid.fit(x_data, y_data)
    return model_grid.best_params_['n_neighbors']


def report_results(model_name, y_test, y_pred):
    print(f"The accuracy of the {model_name} model is ", accuracy_score(y_pred, y_test) * 100, "%")

    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"Weighted F1 Score: {f1:.2f}\n")

    cm = confusion_matrix(y_test, y_pred, labels=Category_set)
    print("Confusion Matrix:\n", cm, "\n")

    print(f"Classification Report {model_name}:")
    print(classification_report(y_test, y_pred, labels=Category_set, target_names=[f'Class {l}' for l in Category_set]))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[f'Class {l}' for l in Category_set])
    disp.plot(cmap="Blues")
    plt.show()


def report_cross_validation(model_name, estimator, x_data, y_data):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'accuracy': 'accuracy',
        'f1_weighted': 'f1_weighted',
    }
    cv_scores = cross_validate(estimator, x_data, y_data, cv=cv, scoring=scoring, n_jobs=-1)

    acc_mean = cv_scores['test_accuracy'].mean()
    acc_std = cv_scores['test_accuracy'].std()
    f1_mean = cv_scores['test_f1_weighted'].mean()
    f1_std = cv_scores['test_f1_weighted'].std()

    print(f"5-Fold Stratified CV - {model_name}")
    print(f"Accuracy: {acc_mean:.3f} (+/- {acc_std:.3f})")
    print(f"Weighted F1: {f1_mean:.3f} (+/- {f1_std:.3f})\n")




def test_knn():
    train_features = TRAIN_X
    train_labels = TRAIN_Y
    test_features = TEST_X
    test_labels = TEST_Y
    print (f'Shape of X_train is {train_features.shape}')
    print (f'Shape of y_train is {train_labels.shape}')
    print (f'Shape of X_test is {test_features.shape}')
    print (f'Shape of y_test is {test_labels.shape}')

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_features)
    X_test_scaled = scaler.transform(test_features)

    best_k = find_best_knn_k(X_train_scaled, train_labels)
    print(f'Best value of k is {best_k}')

    model = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean')
    model.fit(X_train_scaled, train_labels)
    y_pred = model.predict(X_test_scaled)

    report_results('KNN', test_labels, y_pred)


def test_decision_tree():
    train_features = TRAIN_X
    train_labels = TRAIN_Y
    test_features = TEST_X
    test_labels = TEST_Y

    model = DecisionTreeClassifier(random_state=0)
    model.fit(train_features, train_labels)
    y_pred = model.predict(test_features)

    report_results('Decision Tree', test_labels, y_pred)



def test_svm():
    train_features = TRAIN_X
    train_labels = TRAIN_Y
    test_features = TEST_X
    test_labels = TEST_Y

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_features)
    X_test_scaled = scaler.transform(test_features)

    svm = SVC(probability=False, random_state=0)
    svm_param = {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto'],
    }
    svm_grid = GridSearchCV(svm, svm_param, cv=3, n_jobs=-1)
    svm_grid.fit(X_train_scaled, train_labels)
    print(f"Best SVM params: {svm_grid.best_params_}")

    best_svm = svm_grid.best_estimator_
    y_pred = best_svm.predict(X_test_scaled)

    report_results('SVM', test_labels, y_pred)


def test_ensemble():
    train_features = TRAIN_X
    train_labels = TRAIN_Y
    test_features = TEST_X
    test_labels = TEST_Y

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_features)
    X_test_scaled = scaler.transform(test_features)

    knn_grid = GridSearchCV(
        KNeighborsClassifier(),
        {'n_neighbors': np.arange(1, 41, 2)},
        cv=3,
        n_jobs=-1,
    )
    knn_grid.fit(X_train_scaled, train_labels)
    best_k = knn_grid.best_params_['n_neighbors']
    print(f"Best Ensemble KNN k: {best_k}")

    svm_grid = GridSearchCV(
        SVC(probability=True, random_state=0),
        {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto'],
        },
        cv=3,
        n_jobs=-1,
    )
    svm_grid.fit(X_train_scaled, train_labels)
    print(f"Best Ensemble SVM params: {svm_grid.best_params_}")

    ensemble = VotingClassifier(
        estimators=[
            ('knn', KNeighborsClassifier(n_neighbors=best_k, metric='euclidean')),
            ('dt', DecisionTreeClassifier(random_state=0)),
            ('svm', svm_grid.best_estimator_),
        ],
        voting='soft',
    )
    ensemble.fit(X_train_scaled, train_labels)
    y_pred = ensemble.predict(X_test_scaled)

    report_results('Ensemble (KNN + Decision Tree + SVM)', test_labels, y_pred)


def test_stratified_cv():
    train_features = TRAIN_X
    train_labels = TRAIN_Y

    cv_knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=find_best_knn_k(StandardScaler().fit_transform(train_features), train_labels), metric='euclidean')
    )
    cv_dt = DecisionTreeClassifier(random_state=0)
    cv_svm = make_pipeline(
        StandardScaler(),
        SVC(C=10, kernel='rbf', gamma='scale', probability=True, random_state=0)
    )

    best_k = find_best_knn_k(StandardScaler().fit_transform(train_features), train_labels)
    cv_stack = StackingClassifier(
        estimators=[
            ('knn', make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k, metric='euclidean'))),
            ('dt', DecisionTreeClassifier(random_state=0)),
            ('svm', make_pipeline(StandardScaler(), SVC(C=10, kernel='rbf', gamma='scale', probability=True, random_state=0))),
        ],
        final_estimator=LogisticRegression(max_iter=2000),
        stack_method='predict_proba',
        n_jobs=-1,
    )

    report_cross_validation('KNN', cv_knn, train_features, train_labels)
    report_cross_validation('Decision Tree', cv_dt, train_features, train_labels)
    report_cross_validation('SVM', cv_svm, train_features, train_labels)
    report_cross_validation('Stacking (KNN + Decision Tree + SVM)', cv_stack, train_features, train_labels)


def test_stacking_model():
    train_features = TRAIN_X
    train_labels = TRAIN_Y
    test_features = TEST_X
    test_labels = TEST_Y

    stacking_model = StackingClassifier(
        estimators=[
            ('knn', make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=find_best_knn_k(StandardScaler().fit_transform(train_features), train_labels), metric='euclidean'))),
            ('dt', DecisionTreeClassifier(random_state=0)),
            ('svm', make_pipeline(StandardScaler(), SVC(C=10, kernel='rbf', gamma='scale', probability=True, random_state=0))),
        ],
        final_estimator=LogisticRegression(max_iter=2000),
        stack_method='predict_proba',
        n_jobs=-1,
    )
    stacking_model.fit(train_features, train_labels)
    y_pred = stacking_model.predict(test_features)

    report_results('Stacking (KNN + Decision Tree + SVM)', test_labels, y_pred)



if __name__ == "__main__":
    test_stratified_cv()
    test_knn()
    test_decision_tree()
    test_svm()
    test_ensemble()
    test_stacking_model()