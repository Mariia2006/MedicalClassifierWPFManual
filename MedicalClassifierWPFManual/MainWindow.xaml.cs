using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Controls;

namespace MedicalClassifierWPFManual
{
    public partial class MainWindow : Window
    {
        static readonly string DataPath = Path.Combine(AppContext.BaseDirectory, "data.txt");
        static readonly string ModelPath = Path.Combine(AppContext.BaseDirectory, "model.txt");
        static int featureCount = 12;

        List<ModelInput> data = new List<ModelInput>();
        float[][] weights;
        float[] biases;
        string[] classes = { "Healthy", "Diabetes", "Cardio", "Liver" };

        public MainWindow()
        {
            InitializeComponent();
            System.Threading.Thread.CurrentThread.CurrentCulture = CultureInfo.GetCultureInfo("en-US");
            System.Threading.Thread.CurrentThread.CurrentUICulture = CultureInfo.GetCultureInfo("en-US");

            InitManualModel();

            if (File.Exists(DataPath))
            {
                var result = LoadCsv(DataPath);
                data = result.Data;
            }

            LoadModel();

            if (data.Count > 0)
                GradientDescent(data, 0.01f, 50);
        }

        private void InitManualModel()
        {
            weights = new float[classes.Length][];
            biases = new float[classes.Length];
            for (int i = 0; i < classes.Length; i++)
                weights[i] = new float[featureCount];
        }

        private void TrainButton_Click(object sender, RoutedEventArgs e)
        {
            var input = ReadInputs();
            if (input == null) return;

            string label = GetSelectedLabel();
            if (label == null)
            {
                MessageBox.Show("Оберіть Label для навчання!");
                return;
            }

            input.Label = label;
            data.Add(input);

            var csvLine = string.Join(",", input.Features.Select(f => f.ToString(CultureInfo.InvariantCulture))) + "," + label;
            File.AppendAllText(DataPath, csvLine + Environment.NewLine);

            GradientDescent(data, 0.1f, 200);

            SaveModel();

            OutputTextBox.Text = $"Модель оновлена.\nПрогноз: {PredictManual(input)}";
        }

        private string GetSelectedLabel()
        {
            if (HealthyRadio.IsChecked == true) return "Healthy";
            if (DiabetesRadio.IsChecked == true) return "Diabetes";
            if (CardioRadio.IsChecked == true) return "Cardio";
            if (LiverRadio.IsChecked == true) return "Liver";
            return null;
        }

        private string PredictManual(ModelInput input)
        {
            float[] logits = ComputeLogits(input.Features);
            float[] probs = ManualSoftmax(logits);
            int maxIndex = Array.IndexOf(probs, probs.Max());
            return classes[maxIndex];
        }

        private void PredictButton_Click(object sender, RoutedEventArgs e)
        {
            var input = ReadInputs();
            if (input == null) return;

            float[] logits = ComputeLogits(input.Features);
            float[] probabilities = ManualSoftmax(logits);
            int maxIndex = Array.IndexOf(probabilities, probabilities.Max());
            string predictedLabel = classes[maxIndex];

            string output = $"Прогноз: {predictedLabel}\nЙмовірності:\n";
            for (int i = 0; i < probabilities.Length; i++)
                output += $"  {classes[i]}: {probabilities[i]:F4}\n";

            OutputTextBox.Text = output;
        }

        private float[] ComputeLogits(float[] features)
        {
            int classCount = weights.Length;
            float[] logits = new float[classCount];
            for (int j = 0; j < classCount; j++)
            {
                float sum = 0;
                for (int i = 0; i < features.Length; i++)
                    sum += features[i] * weights[j][i];
                logits[j] = sum + biases[j];
            }
            return logits;
        }

        private float[] ManualSoftmax(float[] logits)
        {
            float maxLogit = logits.Max();
            float[] expValues = new float[logits.Length];
            float sumExp = 0;
            for (int i = 0; i < logits.Length; i++)
            {
                expValues[i] = (float)Math.Exp(logits[i] - maxLogit);
                sumExp += expValues[i];
            }
            float[] softmax = new float[logits.Length];
            for (int i = 0; i < logits.Length; i++)
                softmax[i] = expValues[i] / sumExp;
            return softmax;
        }

        private void GradientDescent(List<ModelInput> trainingData, float learningRate, int epochs)
        {
            int classCount = classes.Length;
            int featureLen = featureCount;

            for (int epoch = 0; epoch < epochs; epoch++)
            {
                foreach (var sample in trainingData)
                {
                    float[] logits = ComputeLogits(sample.Features);
                    float[] probs = ManualSoftmax(logits);

                    float[] y = new float[classCount];
                    int correctIndex = Array.IndexOf(classes, sample.Label);
                    y[correctIndex] = 1;

                    for (int j = 0; j < classCount; j++)
                    {
                        float error = probs[j] - y[j];
                        for (int i = 0; i < featureLen; i++)
                            weights[j][i] -= learningRate * error * sample.Features[i];
                        biases[j] -= learningRate * error;
                    }
                }
            }
        }

        private void SaveModel()
        {
            using var writer = new StreamWriter(ModelPath);
            writer.WriteLine($"#MODEL {DateTime.Now}");
            writer.WriteLine($"Samples={data.Count}");
            for (int j = 0; j < classes.Length; j++)
            {
                string weightLine = string.Join(",", weights[j].Select(w => w.ToString(CultureInfo.InvariantCulture)));
                writer.WriteLine($"{classes[j]},{weightLine},{biases[j].ToString(CultureInfo.InvariantCulture)}");
            }
        }

        private void LoadModel()
        {
            if (!File.Exists(ModelPath)) return;
            var lines = File.ReadAllLines(ModelPath)
                            .Where(l => !string.IsNullOrWhiteSpace(l) && !l.StartsWith("#"))
                            .ToList();

            if (lines.Count == 0) return;

            for (int j = 0; j < classes.Length && j < lines.Count; j++)
            {
                var parts = lines[j].Split(',').Select(s => s.Trim()).ToArray();
                if (parts.Length < featureCount + 2) continue;

                weights[j] = new float[featureCount];
                for (int i = 0; i < featureCount; i++)
                    float.TryParse(parts[i + 1], NumberStyles.Any, CultureInfo.InvariantCulture, out weights[j][i]);
                float.TryParse(parts[^1], NumberStyles.Any, CultureInfo.InvariantCulture, out biases[j]);
            }
        }

        private ModelInput ReadInputs()
        {
            float[] features = new float[featureCount];
            TextBox[] boxes = { GlucoseTextBox, SystolicBPTextBox, DiastolicBPTextBox, HbA1cTextBox,
                                CholesterolTextBox, CreatinineTextBox, BUNTextBox, HeartRateTextBox,
                                ALTTextBox, WeightTextBox, AlbuminTextBox, BilirubinTextBox };

            for (int i = 0; i < featureCount; i++)
            {
                if (!float.TryParse(boxes[i].Text.Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out features[i]))
                {
                    MessageBox.Show($"Помилка у полі: {boxes[i].Name}");
                    return null;
                }
            }

            return new ModelInput { Features = features };
        }

        private void ClearButton_Click(object sender, RoutedEventArgs e)
        {
            TextBox[] boxes = { GlucoseTextBox, SystolicBPTextBox, DiastolicBPTextBox, HbA1cTextBox,
                        CholesterolTextBox, CreatinineTextBox, BUNTextBox, HeartRateTextBox,
                        ALTTextBox, WeightTextBox, AlbuminTextBox, BilirubinTextBox };

            foreach (var box in boxes)
                box.Text = "";

            HealthyRadio.IsChecked = false;
            DiabetesRadio.IsChecked = false;
            CardioRadio.IsChecked = false;
            LiverRadio.IsChecked = false;
            OutputTextBox.Text = "";
        }

        private void InfoButton_Click(object sender, RoutedEventArgs e)
        {
            string msg =
                @"Нормальні медичні показники:
                Рівень глюкози: 3.9–5.5 ммоль/л
                Систолічний тиск: 90–120 мм рт. ст.
                Діастолічний тиск: 60–80 мм рт. ст.
                HbA1c: <5.7 %
                Холестерин: <5.2 ммоль/л
                Креатинін: 0.6–1.3 мг/дл
                BUN (Сечовина): 7–20 мг/дл
                Пульс: 60–100 уд/хв
                ALT (АЛТ): <56 Од/л
                Вага: орієнтовно
                Альбумін: 3.4–5.4 г/дл
                Білірубін: 0.1–1.2 мг/дл";
            MessageBox.Show(msg, "Нормальні значення");
        }

        (List<ModelInput> Data, int FeatureCount) LoadCsv(string path)
        {
            var list = new List<ModelInput>();
            using var reader = new StreamReader(path);
            string header = reader.ReadLine();
            string line;
            while ((line = reader.ReadLine()) != null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                var parts = line.Split(',').Select(s => s.Trim()).ToArray();
                if (parts.Length < featureCount + 1) continue;

                float[] features = new float[featureCount];
                bool ok = true;
                for (int i = 0; i < featureCount; i++)
                {
                    if (!float.TryParse(parts[i].Replace(',', '.'), NumberStyles.Any, CultureInfo.InvariantCulture, out float v))
                    {
                        ok = false; break;
                    }
                    features[i] = v;
                }
                if (!ok) continue;

                string label = parts[featureCount];
                list.Add(new ModelInput { Features = features, Label = label });
            }
            return (list, featureCount);
        }
    }

    public class ModelInput
    {
        public float[] Features { get; set; }
        public string Label { get; set; }
    }
}