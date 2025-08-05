import pytest
import pandas as pd
import matplotlib.pyplot as plt
from APSystem import ProductPreferenceAnalysis, DatabaseConnection, SalesAnalyzer, AnalysisFactory

@pytest.fixture
def setup_data():
    """Create sample data and initialize DatabaseConnection."""
    sales_data = pd.DataFrame({
        'Branch_ID': ['B001', 'B001', 'B002'],
        'Date': ['2025-01-01', '2025-01-15', '2025-01-15'],
        'Product_ID': ['P001', 'P002', 'P001'],
        'Product_Name': ['Product A', 'Product B', 'Product A'],
        'Sale_Quantity': [10, 15, 20],
        'Unit_Price': [100.0, 150.0, 100.0],
        'Total_Amount': [1000.0, 2250.0, 2000.0]
    })
    db = DatabaseConnection()
    db.sales_data = sales_data
    analyzer = SalesAnalyzer()
    yield db, analyzer
    plt.close('all')

def test_product_preference_analysis(setup_data):
    """Test ProductPreferenceAnalysis for a specific branch and month."""
    db, analyzer = setup_data
    strategy = AnalysisFactory.create_analysis("product_preference")
    analyzer.set_strategy(strategy)
    params = {'year': 2025, 'month': 1, 'branch': 'B001'}

    fig, result_df = analyzer.perform_analysis(params)

    assert list(result_df.columns) == ['Product_ID', 'Product_Name', 'Units Sold']
    assert len(result_df) == 2  # Two products in B001 for January
    assert result_df['Units Sold'].sum() == 25  # 10 + 15 units
    assert isinstance(fig, plt.Figure)