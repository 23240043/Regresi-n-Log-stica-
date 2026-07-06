import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

correos = [
    "gana dinero rapido haz clic aqui ahora",
    "oferta exclusiva solo por hoy compra ya",
    "gratis premio reclama tu regalo ahora mismo",
    "eres el ganador reclama tu dinero ya",
    "prestamo aprobado haz clic para recibir dinero",
    "descuento increible compra ahora oferta limitada",
    "felicidades ganaste un premio reclama ya",
    "dinero facil trabaja desde casa clic aqui",
    "reunion de equipo programada para el lunes",
    "adjunto encontraras el reporte solicitado",
    "nos vemos manana en la oficina temprano",
    "el profesor envio la tarea de la semana",
    "recuerda la junta con el cliente a las diez",
    "aqui esta la factura del mes pasado",
    "gracias por tu ayuda con el proyecto",
    "el examen final sera la proxima semana",
]
etiquetas = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]  # 1 = spam, 0 = ham

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(correos)
y = np.array(etiquetas)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

modelo = LogisticRegression()
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
print("Exactitud (accuracy):", accuracy_score(y_test, y_pred))
print("\nMatriz de confusión:\n", confusion_matrix(y_test, y_pred))
print("\nReporte de clasificación:\n", classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

nuevos_correos = [
    "haz clic aqui y gana dinero gratis ahora",
    "hola, adjunto el reporte de la reunion de manana",
    "felicidades reclama tu premio ahora mismo",
]
X_nuevos = vectorizer.transform(nuevos_correos)
probabilidades = modelo.predict_proba(X_nuevos)[:, 1]
predicciones = modelo.predict(X_nuevos)

print("\nPredicciones sobre correos nuevos:")
for correo, pred, prob in zip(nuevos_correos, predicciones, probabilidades):
    etiqueta = "SPAM" if pred == 1 else "NO SPAM"
    print(f' - "{correo}" -> {etiqueta}  (P(spam) = {prob:.2f})')
