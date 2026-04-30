# Supabase Setup

## 1. Create the project

1. Create a new project in Supabase.
2. Wait until the database is fully provisioned.
3. Open the SQL editor in the Supabase dashboard.

## 2. Create the `transactions` table

Run the SQL in [supabase_schema.sql](/home/ofe/Desktop/test_app/supabase_schema.sql).

That script creates:

- the `public.transactions` table expected by `test.py`
- indexes for the main filters
- permissive RLS policies so the app can `select`, `insert`, and `delete`

## 3. Get your API credentials

From the Supabase project settings, copy:

- `Project URL`
- `anon` key or `service_role` key

For this Streamlit app, either key works because the calls run server-side.
For a school/demo app, `SUPABASE_KEY` with the `anon` key is usually enough if you keep the provided policies.

## 4. Create Streamlit secrets

Create `.streamlit/secrets.toml` in this project and put:

```toml
SUPABASE_URL = "https://YOUR-PROJECT-ID.supabase.co"
SUPABASE_KEY = "YOUR_SUPABASE_KEY"
```

You can also start from [secrets.toml.example](/home/ofe/Desktop/test_app/.streamlit/secrets.toml.example).

## 5. Install dependencies

```bash
pip install -r requirements.txt
```

If you use the existing local environment in this folder:

```bash
streamlit_env/bin/pip install -r requirements.txt
```

## 6. Start the app

```bash
streamlit run test.py
```

Or with the local environment:

```bash
streamlit_env/bin/streamlit run test.py
```

## 7. Load initial data

You have two ready-made CSV files:

- [data.csv](/home/ofe/Desktop/test_app/data.csv): minimal import template
- [smart_budget_data.csv](/home/ofe/Desktop/test_app/smart_budget_data.csv): larger demo dataset

In the app:

1. Open `Collecte des Donnees`
2. Go to `Import CSV`
3. Upload one of the CSV files
4. Click `Confirmer l'importation`

## 8. If the app still shows demo mode

Check these points:

1. `supabase` is installed: `pip show supabase`
2. `.streamlit/secrets.toml` exists in this project
3. the table name is exactly `transactions`
4. the SQL script ran without errors
5. the key and URL belong to the same Supabase project

## Notes

- Until Supabase is configured, the app falls back to `smart_budget_data.csv` in read-only mode.
- If Supabase is connected but the table is empty, the app will tell you and wait for an import.
- If you want stricter security later, tighten the RLS policies after the first successful test.
