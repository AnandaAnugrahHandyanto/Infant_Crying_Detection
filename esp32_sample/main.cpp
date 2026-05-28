// esp32_sample/main.cpp
/*
 * Example ESP32 Arduino sketch that connects to Wi‑Fi and sends a string
 * to Firebase Realtime Database at the path "/status_bayi".
 *
 * Libraries required (install via Arduino Library Manager):
 *   - Firebase ESP Client (Firebase-ESP-Client) or Firebase-ESP32
 *   - WiFi (built‑in for ESP32)
 */

#include <WiFi.h>
#include <FirebaseESP32.h>  // Adjust include if using a different Firebase library

// Replace with your network credentials
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// Replace with your Firebase project credentials
#define FIREBASE_HOST "YOUR_PROJECT_ID.firebaseio.com"
#define FIREBASE_AUTH "YOUR_DATABASE_SECRET_OR_WEB_API_KEY"

FirebaseData firebaseData;

void setup() {
  Serial.begin(115200);
  // Connect to Wi‑Fi
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi‑Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print('.');
  }
  Serial.println();
  Serial.print("Connected. IP address: ");
  Serial.println(WiFi.localIP());

  // Initialize Firebase
  Firebase.begin(FIREBASE_HOST, FIREBASE_AUTH);
  Firebase.reconnectWiFi(true);

  // Optional: set write size, timeouts, etc.
  Firebase.setWriteSizeLimit(FIREBASE_WRITE_SIZE_LIMIT_SMALL);
}

void loop() {
  // Example payload – send a simple status string
  String status = "bayi_tersedak"; // or any status you want to report
  if (Firebase.setString(firebaseData, "/status_bayi", status)) {
    Serial.println("Data sent successfully.");
  } else {
    Serial.print("Failed to send data: ");
    Serial.println(firebaseData.errorReason());
  }
  // Send every 10 seconds (adjust as needed)
  delay(10000);
}
