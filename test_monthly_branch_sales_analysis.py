import pytest
import pandas as pd
import matplotlib.pyplot as plt
from APSystem import MonthlyBranchSalesAnalysis, DatabaseConnection, SalesAnalyzer, AnalysisFactory

@pytest.fixture
def setup_data():
    """Create sample data and initialize DatabaseConnection."""
    sales_data = pd.DataFrame({
        'Branch_ID': ['B001', 'B001', 'B002', 'B002'],
        'Date': ['2025-01-01', '2025-02-01', '2025-01-15', '2025-02-15'],
        'Product_ID': ['P001', 'P002', 'P001', 'P003'],
        'Product_Name': ['Product A', 'Product B', 'Product A', 'Product C'],
        'Sale_Quantity': [10, 15, 20, 25],
        'Unit_Price': [100.0, 150.0, 100.0, 200.0],
        'Total_Amount': [1000.0, 2250.0, 2000.0, 5000.0]
    })
    db = DatabaseConnection()
    db.sales_data = sales_data
    analyzer = SalesAnalyzer()
    yield db, analyzer
    plt.close('all')

def test_monthly_branch_sales_all_branches(setup_data):
    """Test MonthlyBranchSalesAnalysis for all branches in a specific month."""
    db, analyzer = setup_data
    strategy = AnalysisFactory.create_analysis("monthly_branch")
    analyzer.set_strategy(strategy)
    params = {'year': 2025, 'month': 1, 'branch': None}

    fig, result_df = analyzer.perform_analysis(params)

    assert list(result_df.columns) == ['Branch_ID', 'Total Sales']
    assert len(result_df) == 2  # Two branches in January
    assert result_df['Total Sales'].sum() == 3000.0  # 1000 + 2000
    assert isinstance(fig, plt.Figure)

def test_monthly_branch_sales_specific_branch(setup_data):
    """Test MonthlyBranchSalesAnalysis for a specific branch's yearly trend."""
    db, analyzer = setup_data
    strategy = AnalysisFactory.create_analysis("monthly_branch")
    analyzer.set_strategy(strategy)
    params = {'year': 2025, 'month': None, 'branch': 'B001'}

    fig, result_df = analyzer.perform_analysis(params)

    assert list(result_df.columns) == ['Month (1-12)', 'Total Sales']
    assert len(result_df) == 2  # Two months for B001
    assert result_df['Total Sales'].sum() == 3250.0  # 1000 + 2250
    assert isinstance(fig, plt.Figure)