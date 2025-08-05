import pytest
import pandas as pd
import matplotlib.pyplot as plt
from APSystem import PriceAnalysis, DatabaseConnection, SalesAnalyzer, AnalysisFactory

@pytest.fixture
def setup_data():
    """Create sample data and initialize DatabaseConnection."""
    sales_data = pd.DataFrame({
        'Branch_ID': ['B001', 'B001', 'B002'],
        'Date': ['2025-01-01', '2025-02-01', '2025-01-15'],
        'Product_ID': ['P001', 'P001', 'P001'],
        'Product_Name': ['Product A', 'Product A', 'Product A'],
        'Sale_Quantity': [10, 15, 20],
        'Unit_Price': [100.0, 120.0, 100.0],
        'Total_Amount': [1000.0, 1800.0, 2000.0]
    })
    db = DatabaseConnection()
    db.sales_data = sales_data
    analyzer = SalesAnalyzer()
    yield db, analyzer
    plt.close('all')

def test_price_analysis(setup_data):
    """Test PriceAnalysis for a specific product over a date range."""
    db, analyzer = setup_data
    strategy = AnalysisFactory.create_analysis("price")
    analyzer.set_strategy(strategy)
    params = {
        'product_id': 'P001',
        'start_date': '2025-01-01',
        'end_date': '2025-02-28'
    }

    fig, result_df = analyzer.perform_analysis(params)

    assert list(result_df.columns) == ['Month', 'Average Price']
    assert len(result_df) == 2  # Two months for P001
    assert result_df['Average Price'].iloc[0] == 100.0  # January price
    assert result_df['Average Price'].iloc[1] == 120.0  # February price
    assert isinstance(fig, plt.Figure)