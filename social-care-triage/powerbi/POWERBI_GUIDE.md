# Power BI dashboard

**Data:** `airlines_triage_dashboard.xlsx` (sheets: TestTweets, CaptureCurve, Airlines, Reasons), written from the notebook outputs. **Theme:** `pencil_on_paper_theme.json` (View → Themes → Browse for themes), matching the charts and the video.

## Build (Power BI Desktop or app.powerbi.com → Create → Excel)

1. Get data → Excel workbook → `airlines_triage_dashboard.xlsx` → tick every sheet → Load.
2. Apply the theme. Page size 16:9, background #F6F3EC.
3. Visuals:
   * Line chart: CaptureCurve[capacity] on x; FIFO, Triage model and Perfect model on y
   * Bar chart: Airlines[airline] by Airlines[complaint_share]
   * Stacked bar: Reasons[negativereason] by Reasons[complaints], legend Reasons[airline]
   * Card: % of TestTweets[negative] where queue_share <= 0.30 (the fast window); slicer on queue_share
   * Table: TestTweets[priority] with count and % negative; slicer TestTweets[airline]
4. Title text box: the project's one-line result from the README. Save as `dashboard.pbix` in this folder.
