# Image_Makeover

## Run the app

Start the app:

```powershell
streamlit run app.py
```

On the first launch, create a username and a password of at least 12 characters
on the setup page. The app stores a salted password hash in
`.streamlit/auth.db` (not the plaintext password); this local database is
gitignored. Later launches show the login page. To reset the local account,
stop the app, remove `.streamlit/auth.db`, and start the app again.

After signing in, upload a content photo and a style photo to create and
download your makeover.
