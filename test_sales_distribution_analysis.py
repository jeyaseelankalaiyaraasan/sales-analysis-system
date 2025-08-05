import pytest
import pandas as pd
import matplotlib.pyplot as plt
from APSystem import SalesDistributionAnalysis, DatabaseConnection, SalesAnalyzer, AnalysisFactory  # Updated import

@pytest.fixture
def setup_data():
    """Create sample data and initialize DatabaseConnection."""
    sales_data = pd.DataFrame({
        'Branch_ID': ['B001', 'B001'],
        'Date': ['2025-01-01', '2025-02-01'],
        'Product_ID': ['P001', 'P002'],
        'Product_Name': ['Product A', 'Product B'],
        'Sale_Quantity': [10, 15],
        'Unit_Price': [100.0, 150.0],
        'Total_Amount': [1000.0, 2250.0]
    })
    purchase_data = pd.DataFrame({
        'Branch_ID': ['B001', 'B001'],
        'Date': ['2025-01-01', '2025-01-15'],
        'Product_ID': ['P001', 'P002'],
        'Product_Name': ['Product A', 'Product B'],
        'Purchase_Qty': [50, 30]
    })
    db = DatabaseConnection()
    db.sales_data = sales_data
    db.purchase_data = purchase_data
    analyzer = SalesAnalyzer()
    yield db, analyzer
    plt.close('all')

def test_sales_distribution_analysis(setup_data):
    """Test SalesDistributionAnalysis for a branch over a date range."""
    db, analyzer = setup_data
    strategy = AnalysisFactory.create_analysis("sales_distribution")
    analyzer.set_strategy(strategy)
    params = {
        'branch': 'B001',
        'start_date': '2025-01-01',
        'end_date': '2025-02-28'
    }

    fig, result_df = analyzer.perform_analysis(params)

    # Check DataFrame structure
    assert list(result_df.columns) == ['Product_Name', 'Purchased Quantity', 'Sold Quantity', 'Sold (%)']
    assert len(result_df) == 2  # Two products with purchases

    # Check percentages by product to avoid sorting issues
    p001_row = result_df[result_df['Product_Name'] == 'Product A']
    p002_row = result_df[result_df['Product_Name'] == 'Product B']
    assert p001_row['Sold (%)'].iloc[0] == 20.0  # 10/50 * 100 for P001
    assert p002_row['Sold (%)'].iloc[0] == 50.0  # 15/30 * 100 for P002
    assert isinstance(fig, plt.Figure)