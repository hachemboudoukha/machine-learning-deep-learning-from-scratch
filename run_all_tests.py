"""
Master test runner for all modules
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from machine_learning.KNN.test_knn import test_knn_classification
from machine_learning.SVM.test_svm import test_svm, test_kernel_svm
from machine_learning.Naive_Bayes.test_naive_bayes import test_gaussian_naive_bayes
from machine_learning.K_Means.test_kmeans import test_kmeans
from machine_learning.Linear_Regression.test_linear_regression import (
    test_linear_regression,
)
from machine_learning.Logistic_Regression.test_logistic_regression import (
    test_logistic_regression,
)
from machine_learning.Decision_Tree.test_decision_tree import test_decision_tree
from machine_learning.Random_Forest.test_random_forest import test_random_forest


def run_all_tests():
    """Run all test modules"""
    print("=" * 60)
    print("Running All Tests")
    print("=" * 60)
    print()

    tests = [
        ("KNN", test_knn_classification),
        ("SVM", test_svm),
        ("Kernel SVM", test_kernel_svm),
        ("Naive Bayes", test_gaussian_naive_bayes),
        ("K-Means", test_kmeans),
        ("Linear Regression", test_linear_regression),
        ("Logistic Regression", test_logistic_regression),
        ("Decision Tree", test_decision_tree),
        ("Random Forest", test_random_forest),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            print(f"\nTesting {name}...")
            print("-" * 60)
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"✗ {name} test failed: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {name} test error: {e}")
            failed += 1

    print()
    print("=" * 60)
    print(f"Test Summary: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
