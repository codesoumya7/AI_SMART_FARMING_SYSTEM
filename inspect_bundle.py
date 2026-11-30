import joblib

bundle = joblib.load("models/crop_recommendation_bundle.pkl")

print(type(bundle))

if isinstance(bundle, dict):
    print("Bundle keys:")
    for k in bundle.keys():
        print(" -", k)
else:
    print("Bundle is not a dict:", bundle)
