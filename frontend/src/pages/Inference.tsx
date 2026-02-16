import { useState, useEffect } from 'react';
import {
  Select, Button, Input, Upload, Card, Space, Typography, message,
  Table, Tag, Divider, Tabs, Row, Col, Statistic,
} from 'antd';
import { UploadOutlined, SendOutlined } from '@ant-design/icons';
import { getModels, predictSentences, predictPdf } from '../services/api';

const { Title, Text } = Typography;

interface ModelInfo {
  name: string;
  classifier_name: string;
}

interface SentenceResult {
  sentence: string;
  prediction: string;
  confidence?: number;
}

interface PageResult {
  page: number;
  relevance_score: number;
  prediction: string;
  total_sentences: number;
  relevant_sentences: number;
}

export default function Inference() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [sentenceInput, setSentenceInput] = useState('');
  const [sentenceResults, setSentenceResults] = useState<SentenceResult[]>([]);
  const [pageResults, setPageResults] = useState<PageResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [pdfFilename, setPdfFilename] = useState('');

  useEffect(() => {
    getModels().then((r) => setModels(r.data));
  }, []);

  const handleSentencePredict = async () => {
    if (!selectedModel) {
      message.warning('Please select a model');
      return;
    }
    const sentences = sentenceInput
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    if (sentences.length === 0) {
      message.warning('Please enter at least one sentence');
      return;
    }

    setLoading(true);
    setPageResults([]);
    try {
      const res = await predictSentences(selectedModel, sentences);
      setSentenceResults(res.data.results);
    } catch (err: unknown) {
      const error = err as { response?: { data?: { detail?: string } } };
      message.error(error.response?.data?.detail || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  const handlePdfPredict = async (file: File) => {
    if (!selectedModel) {
      message.warning('Please select a model first');
      return false;
    }
    setLoading(true);
    setSentenceResults([]);
    try {
      const res = await predictPdf(selectedModel, file);
      setSentenceResults(res.data.sentence_results);
      setPageResults(res.data.page_results);
      setPdfFilename(res.data.filename);
    } catch (err: unknown) {
      const error = err as { response?: { data?: { detail?: string } } };
      message.error(error.response?.data?.detail || 'Prediction failed');
    } finally {
      setLoading(false);
    }
    return false;
  };

  const sentenceColumns = [
    ...(pageResults.length > 0
      ? [{ title: 'Page', dataIndex: 'page', width: 70, sorter: (a: SentenceResult & { page?: number }, b: SentenceResult & { page?: number }) => (a.page || 0) - (b.page || 0) }]
      : []),
    { title: 'Sentence', dataIndex: 'sentence', ellipsis: true },
    {
      title: 'Prediction',
      dataIndex: 'prediction',
      width: 120,
      filters: [
        { text: 'Relevant', value: 'relevant' },
        { text: 'Irrelevant', value: 'irrelevant' },
      ],
      onFilter: (value: unknown, record: SentenceResult) => record.prediction === value,
      render: (val: string) => (
        <Tag color={val === 'relevant' ? 'green' : 'red'}>{val}</Tag>
      ),
    },
    {
      title: 'Confidence',
      dataIndex: 'confidence',
      width: 110,
      render: (val?: number) => val != null ? `${(val * 100).toFixed(1)}%` : '-',
      sorter: (a: SentenceResult, b: SentenceResult) => (a.confidence || 0) - (b.confidence || 0),
    },
  ];

  const pageColumns = [
    { title: 'Page', dataIndex: 'page', width: 70 },
    {
      title: 'Prediction',
      dataIndex: 'prediction',
      width: 120,
      render: (val: string) => (
        <Tag color={val === 'relevant' ? 'green' : 'red'}>{val}</Tag>
      ),
    },
    {
      title: 'Relevance Score',
      dataIndex: 'relevance_score',
      width: 140,
      render: (val: number) => `${(val * 100).toFixed(1)}%`,
    },
    { title: 'Total Sentences', dataIndex: 'total_sentences', width: 140 },
    { title: 'Relevant Sentences', dataIndex: 'relevant_sentences', width: 150 },
  ];

  return (
    <div>
      <Title level={4}>Inference</Title>
      <Text type="secondary">
        Select a trained model and classify sentences or PDF documents.
      </Text>

      <Divider />

      <Card size="small" style={{ marginBottom: 16 }}>
        <Space>
          <Text strong>Model:</Text>
          <Select
            placeholder="Select a model"
            value={selectedModel || undefined}
            onChange={setSelectedModel}
            style={{ width: 300 }}
            options={models.map((m) => ({
              label: `${m.name} (${m.classifier_name})`,
              value: m.name,
            }))}
          />
        </Space>
      </Card>

      <Tabs
        items={[
          {
            key: 'sentence',
            label: 'Sentence Input',
            children: (
              <Space direction="vertical" style={{ width: '100%' }}>
                <Input.TextArea
                  rows={6}
                  placeholder="Enter one sentence per line..."
                  value={sentenceInput}
                  onChange={(e) => setSentenceInput(e.target.value)}
                />
                <Button
                  type="primary"
                  icon={<SendOutlined />}
                  onClick={handleSentencePredict}
                  loading={loading}
                >
                  Classify
                </Button>
              </Space>
            ),
          },
          {
            key: 'pdf',
            label: 'PDF Upload',
            children: (
              <Space direction="vertical" style={{ width: '100%' }}>
                <Upload accept=".pdf" showUploadList={false} beforeUpload={handlePdfPredict}>
                  <Button icon={<UploadOutlined />} loading={loading}>
                    Upload PDF for Classification
                  </Button>
                </Upload>
                {pdfFilename && <Text>File: <strong>{pdfFilename}</strong></Text>}
              </Space>
            ),
          },
        ]}
      />

      {/* Page-level results */}
      {pageResults.length > 0 && (
        <>
          <Divider />
          <Card title="Page-Level Results" size="small" style={{ marginBottom: 16 }}>
            <Row gutter={16} style={{ marginBottom: 16 }}>
              <Col>
                <Statistic
                  title="Relevant Pages"
                  value={pageResults.filter((p) => p.prediction === 'relevant').length}
                  suffix={`/ ${pageResults.length}`}
                  valueStyle={{ color: '#52c41a' }}
                />
              </Col>
              <Col>
                <Statistic
                  title="Irrelevant Pages"
                  value={pageResults.filter((p) => p.prediction === 'irrelevant').length}
                  suffix={`/ ${pageResults.length}`}
                  valueStyle={{ color: '#ff4d4f' }}
                />
              </Col>
            </Row>
            <Table
              dataSource={pageResults.map((r) => ({ ...r, key: r.page }))}
              columns={pageColumns}
              size="small"
              pagination={false}
            />
          </Card>
        </>
      )}

      {/* Sentence-level results */}
      {sentenceResults.length > 0 && (
        <>
          <Divider />
          <Card title="Sentence-Level Results" size="small">
            <Row gutter={16} style={{ marginBottom: 16 }}>
              <Col>
                <Statistic title="Total" value={sentenceResults.length} />
              </Col>
              <Col>
                <Statistic
                  title="Relevant"
                  value={sentenceResults.filter((s) => s.prediction === 'relevant').length}
                  valueStyle={{ color: '#52c41a' }}
                />
              </Col>
              <Col>
                <Statistic
                  title="Irrelevant"
                  value={sentenceResults.filter((s) => s.prediction === 'irrelevant').length}
                  valueStyle={{ color: '#ff4d4f' }}
                />
              </Col>
            </Row>
            <Table
              dataSource={sentenceResults.map((r, i) => ({ ...r, key: i }))}
              columns={sentenceColumns}
              size="small"
              pagination={{ pageSize: 50, showSizeChanger: true }}
              scroll={{ y: 400 }}
            />
          </Card>
        </>
      )}
    </div>
  );
}
