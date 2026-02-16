import { useState, useEffect, useRef } from 'react';
import {
  Select, Button, Input, InputNumber, Card, Space, Typography, message,
  Row, Col, Table, Divider, Progress, Slider,
} from 'antd';
import { PlayCircleOutlined, DeleteOutlined } from '@ant-design/icons';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { Popconfirm } from 'antd';
import { getDatasets, getClassifiers, getModels, deleteModel, trainModel } from '../services/api';

const { Title, Text } = Typography;

interface ClassifierParam {
  type: string;
  default: number | string;
  min?: number;
  max?: number;
  options?: string[];
}

interface ClassifierInfo {
  name: string;
  params: Record<string, ClassifierParam>;
}

interface ModelInfo {
  name: string;
  classifier_name: string;
  dataset: string;
  train_metrics: Record<string, unknown>;
  val_metrics: Record<string, unknown>;
  test_metrics: Record<string, unknown>;
}

interface LossPoint {
  epoch: number;
  loss: number;
}

interface Metrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusion_matrix: number[][];
}

export default function Training() {
  const [datasets, setDatasets] = useState<{ name: string; rows: number }[]>([]);
  const [classifiers, setClassifiers] = useState<Record<string, ClassifierInfo>>({});
  const [models, setModels] = useState<ModelInfo[]>([]);

  const [selectedDataset, setSelectedDataset] = useState<string>('');
  const [selectedClassifier, setSelectedClassifier] = useState<string>('');
  const [modelName, setModelName] = useState('');
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [testSize, setTestSize] = useState(0.2);
  const [valSize, setValSize] = useState(0.1);

  const [isTraining, setIsTraining] = useState(false);
  const [progressMsg, setProgressMsg] = useState('');
  const [progressPct, setProgressPct] = useState(0);
  const [lossHistory, setLossHistory] = useState<LossPoint[]>([]);
  const [trainMetrics, setTrainMetrics] = useState<Metrics | null>(null);
  const [valMetrics, setValMetrics] = useState<Metrics | null>(null);
  const [testMetrics, setTestMetrics] = useState<Metrics | null>(null);

  const eventSourceRef = useRef<ReadableStreamDefaultReader | null>(null);

  useEffect(() => {
    getDatasets().then((r) => setDatasets(r.data));
    getClassifiers().then((r) => setClassifiers(r.data));
    getModels().then((r) => setModels(r.data));
  }, []);

  useEffect(() => {
    if (selectedClassifier && classifiers[selectedClassifier]) {
      const defaults: Record<string, unknown> = {};
      Object.entries(classifiers[selectedClassifier].params).forEach(([k, v]) => {
        defaults[k] = v.default;
      });
      setParams(defaults);
    }
  }, [selectedClassifier, classifiers]);

  const handleTrain = async () => {
    if (!selectedDataset || !selectedClassifier || !modelName.trim()) {
      message.warning('Please fill in all required fields');
      return;
    }

    setIsTraining(true);
    setProgressMsg('Starting...');
    setProgressPct(0);
    setLossHistory([]);
    setTrainMetrics(null);
    setValMetrics(null);
    setTestMetrics(null);

    try {
      const response = await trainModel({
        dataset_name: selectedDataset,
        classifier_type: selectedClassifier,
        model_name: modelName.trim(),
        params,
        test_size: testSize,
        val_size: valSize,
      });

      const reader = response.body!.getReader();
      eventSourceRef.current = reader;
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (line.startsWith('event:')) {
            continue;
          }
          if (line.startsWith('data:')) {
            const raw = line.slice(5).trim();
            if (!raw) continue;
            try {
              const data = JSON.parse(raw);

              // Detect event type from data content
              if (data.stage) {
                setProgressMsg(data.message);
                setProgressPct(data.progress || 0);
              }
              if (data.history) {
                setLossHistory((prev) => [...prev, ...data.history]);
                setProgressPct(data.progress || 0);
              }
              if (data.train) {
                setTrainMetrics(data.train);
                setValMetrics(data.val);
                setTestMetrics(data.test);
              }
              if (data.model_name) {
                message.success(data.message);
                getModels().then((r) => setModels(r.data));
              }
              if (data.message && !data.model_name && !data.stage) {
                // error
                message.error(data.message);
              }
            } catch {
              // skip malformed JSON
            }
          }
        }
      }
    } catch (err) {
      message.error('Training failed');
    } finally {
      setIsTraining(false);
      eventSourceRef.current = null;
    }
  };

  const handleDeleteModel = async (name: string) => {
    await deleteModel(name);
    message.success(`Model "${name}" deleted`);
    setModels((prev) => prev.filter((m) => m.name !== name));
  };

  const metricsColumns = [
    { title: 'Split', dataIndex: 'split', width: 100 },
    {
      title: 'Accuracy',
      dataIndex: 'accuracy',
      render: (v: number) => `${(v * 100).toFixed(1)}%`,
    },
    {
      title: 'Precision',
      dataIndex: 'precision',
      render: (v: number) => `${(v * 100).toFixed(1)}%`,
    },
    {
      title: 'Recall',
      dataIndex: 'recall',
      render: (v: number) => `${(v * 100).toFixed(1)}%`,
    },
    {
      title: 'F1 Score',
      dataIndex: 'f1',
      render: (v: number) => `${(v * 100).toFixed(1)}%`,
    },
  ];

  const metricsData = [
    trainMetrics && { key: 'train', split: 'Train', ...trainMetrics },
    valMetrics && { key: 'val', split: 'Validation', ...valMetrics },
    testMetrics && { key: 'test', split: 'Test', ...testMetrics },
  ].filter(Boolean);

  const classifierInfo = selectedClassifier ? classifiers[selectedClassifier] : null;

  return (
    <div>
      <Title level={4}>Model Training</Title>
      <Text type="secondary">
        Select a dataset and classifier, configure parameters, and train a model.
      </Text>

      <Divider />

      <Row gutter={24}>
        <Col span={12}>
          <Card title="Configuration" size="small">
            <Space direction="vertical" style={{ width: '100%' }} size="middle">
              <div>
                <Text strong>Dataset</Text>
                <Select
                  placeholder="Select dataset"
                  value={selectedDataset || undefined}
                  onChange={setSelectedDataset}
                  style={{ width: '100%', marginTop: 4 }}
                  options={datasets.map((d) => ({
                    label: `${d.name} (${d.rows} rows)`,
                    value: d.name,
                  }))}
                />
              </div>

              <div>
                <Text strong>Classifier</Text>
                <Select
                  placeholder="Select classifier"
                  value={selectedClassifier || undefined}
                  onChange={setSelectedClassifier}
                  style={{ width: '100%', marginTop: 4 }}
                  options={Object.entries(classifiers).map(([k, v]) => ({
                    label: v.name,
                    value: k,
                  }))}
                />
              </div>

              <div>
                <Text strong>Model Name</Text>
                <Input
                  placeholder="e.g. my-first-model"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  style={{ marginTop: 4 }}
                />
              </div>

              <Row gutter={16}>
                <Col span={12}>
                  <Text strong>Test Split: {(testSize * 100).toFixed(0)}%</Text>
                  <Slider
                    min={0.1}
                    max={0.4}
                    step={0.05}
                    value={testSize}
                    onChange={setTestSize}
                  />
                </Col>
                <Col span={12}>
                  <Text strong>Validation Split: {(valSize * 100).toFixed(0)}%</Text>
                  <Slider
                    min={0.05}
                    max={0.3}
                    step={0.05}
                    value={valSize}
                    onChange={setValSize}
                  />
                </Col>
              </Row>

              {classifierInfo && (
                <div>
                  <Text strong>Hyperparameters</Text>
                  <div style={{ marginTop: 8 }}>
                    {Object.entries(classifierInfo.params).map(([key, param]) => (
                      <div key={key} style={{ marginBottom: 8 }}>
                        <Text>{key}</Text>
                        {param.type === 'select' ? (
                          <Select
                            value={params[key] as string}
                            onChange={(v) => setParams({ ...params, [key]: v })}
                            style={{ width: '100%', marginTop: 2 }}
                            options={param.options!.map((o) => ({ label: o, value: o }))}
                          />
                        ) : (
                          <InputNumber
                            value={params[key] as number}
                            min={param.min}
                            max={param.max}
                            step={param.type === 'float' ? 0.01 : 1}
                            onChange={(v) => setParams({ ...params, [key]: v })}
                            style={{ width: '100%', marginTop: 2 }}
                          />
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <Button
                type="primary"
                icon={<PlayCircleOutlined />}
                onClick={handleTrain}
                loading={isTraining}
                block
                size="large"
              >
                {isTraining ? 'Training...' : 'Train Model'}
              </Button>
            </Space>
          </Card>
        </Col>

        <Col span={12}>
          {/* Progress */}
          {(isTraining || trainMetrics) && (
            <Card title="Training Progress" size="small" style={{ marginBottom: 16 }}>
              <Progress percent={progressPct} status={isTraining ? 'active' : 'success'} />
              <Text type="secondary">{progressMsg}</Text>
            </Card>
          )}

          {/* Loss chart */}
          {lossHistory.length > 0 && (
            <Card title="Loss Curve" size="small" style={{ marginBottom: 16 }}>
              <ResponsiveContainer width="100%" height={250}>
                <LineChart data={lossHistory}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" />
                  <YAxis />
                  <Tooltip />
                  <Line type="monotone" dataKey="loss" stroke="#1890ff" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </Card>
          )}

          {/* Metrics */}
          {metricsData.length > 0 && (
            <Card title="Model Metrics" size="small" style={{ marginBottom: 16 }}>
              <Table
                dataSource={metricsData}
                columns={metricsColumns}
                size="small"
                pagination={false}
              />
              {testMetrics?.confusion_matrix && (
                <div style={{ marginTop: 16 }}>
                  <Text strong>Confusion Matrix (Test)</Text>
                  <Table
                    dataSource={[
                      {
                        key: 0,
                        label: 'Actual Irrelevant',
                        pred_irrelevant: testMetrics.confusion_matrix[0][0],
                        pred_relevant: testMetrics.confusion_matrix[0][1],
                      },
                      {
                        key: 1,
                        label: 'Actual Relevant',
                        pred_irrelevant: testMetrics.confusion_matrix[1][0],
                        pred_relevant: testMetrics.confusion_matrix[1][1],
                      },
                    ]}
                    columns={[
                      { title: '', dataIndex: 'label', width: 150 },
                      { title: 'Pred Irrelevant', dataIndex: 'pred_irrelevant', width: 130 },
                      { title: 'Pred Relevant', dataIndex: 'pred_relevant', width: 130 },
                    ]}
                    size="small"
                    pagination={false}
                    style={{ marginTop: 8 }}
                  />
                </div>
              )}
            </Card>
          )}
        </Col>
      </Row>

      <Divider />

      {/* Saved models */}
      <Card title="Saved Models" size="small">
        {models.length === 0 ? (
          <Text type="secondary">No models saved yet</Text>
        ) : (
          <Table
            dataSource={models.map((m) => ({ ...m, key: m.name }))}
            size="small"
            pagination={false}
            columns={[
              { title: 'Name', dataIndex: 'name' },
              { title: 'Classifier', dataIndex: 'classifier_name' },
              { title: 'Dataset', dataIndex: 'dataset' },
              {
                title: 'Test F1',
                render: (_: unknown, r: ModelInfo) =>
                  `${((r.test_metrics as unknown as Metrics)?.f1 * 100 || 0).toFixed(1)}%`,
              },
              {
                title: 'Actions',
                render: (_: unknown, r: ModelInfo) => (
                  <Popconfirm title="Delete this model?" onConfirm={() => handleDeleteModel(r.name)}>
                    <Button danger size="small" icon={<DeleteOutlined />} />
                  </Popconfirm>
                ),
              },
            ]}
          />
        )}
      </Card>
    </div>
  );
}
