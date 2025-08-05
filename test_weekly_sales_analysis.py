import pytest
import pandas as pd
import matplotlib.pyplot as plt
from APSystem import WeeklySalesAnalysis, DatabaseConnection, SalesAnalyzer, AnalysisFactory


@pytest.fixture
def setup_data():
    """Create sample data and initialize DatabaseConnection."""
    sales_data = pd.DataFrame({
        'Branch_ID': ['B001', 'B001', 'B002'],
        'Date': ['2025-01-01', '2025-01-10', '2025-01-15'],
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


def test_weekly_sales_analysis(setup_data):
    """Test WeeklySalesAnalysis for Week 1 sales in a specific month."""
    db, analyzer = setup_data
    strategy = AnalysisFactory.create_analysis("weekly")
    analyzer.set_strategy(strategy)
    params = {'year': 2025, 'month': 1}

    fig, result_df = analyzer.perform_analysis(params)

    # Check columns
    assert list(result_df.columns) == ['Week', 'Weekly Sales']

    # Check that result contains at least one week
    assert len(result_df) >= 1

    # Verify sales for Week 1 (should be 1000.0 from '2025-01-01')
    week_1_sales = result_df[result_df['Week'] == 'Week 1']['Weekly Sales']
    assert len(week_1_sales) == 1, "Week 1 should exist in the results"
    assert week_1_sales.iloc[0] == 1000.0, f"Expected Week 1 sales to be 1000.0, got {week_1_sales.iloc[0]}"

    # Verify that the figure is created
    assert isinstance(fig, plt.Figure)