import { useState } from 'react';
import {
  Upload, Button, Table, Checkbox, Input, message, Card, Space, Typography, Tag,
  Divider,
} from 'antd';
import { UploadOutlined, SaveOutlined } from '@ant-design/icons';
import type { UploadFile } from 'antd';
import { extractPdf, createDataset } from '../services/api';

const { Title, Text } = Typography;

interface SentenceRow {
  key: string;
  page: number;
  sentence: string;
  relevant: boolean;
}

export default function DataLabeling() {
  const [sentences, setSentences] = useState<SentenceRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [datasetName, setDatasetName] = useState('');
  const [pdfFilename, setPdfFilename] = useState('');
  const [saving, setSaving] = useState(false);

  const handleUpload = async (file: UploadFile) => {
    setLoading(true);
    try {
      const res = await extractPdf(file as unknown as File);
      const data = res.data;
      setPdfFilename(data.filename);
      setSentences(
        data.sentences.map((s: { page: number; sentence: string }, i: number) => ({
          key: `${i}`,
          page: s.page,
          sentence: s.sentence,
          relevant: true,
        }))
      );
      message.success(`Extracted ${data.total_sentences} sentences from ${data.total_pages} pages`);
    } catch (err: unknown) {
      const error = err as { response?: { data?: { detail?: string } } };
      message.error(error.response?.data?.detail || 'Failed to extract PDF');
    } finally {
      setLoading(false);
    }
    return false;
  };

  const toggleAll = (checked: boolean) => {
    setSentences((prev) => prev.map((s) => ({ ...s, relevant: checked })));
  };

  const togglePage = (page: number, checked: boolean) => {
    setSentences((prev) =>
      prev.map((s) => (s.page === page ? { ...s, relevant: checked } : s))
    );
  };

  const toggleRow = (key: string) => {
    setSentences((prev) =>
      prev.map((s) => (s.key === key ? { ...s, relevant: !s.relevant } : s))
    );
  };

  const handleSave = async () => {
    if (!datasetName.trim()) {
      message.warning('Please enter a dataset name');
      return;
    }
    setSaving(true);
    try {
      const rows = sentences.map((s) => ({
        page: s.page,
        sentence: s.sentence,
        relevance: s.relevant ? 'relevant' : 'irrelevant',
      }));
      await createDataset({ name: datasetName.trim(), rows });
      message.success(`Dataset "${datasetName}" saved with ${rows.length} rows`);
    } catch (err: unknown) {
      const error = err as { response?: { data?: { detail?: string } } };
      message.error(error.response?.data?.detail || 'Failed to save dataset');
    } finally {
      setSaving(false);
    }
  };

  // Group by page for page-level controls
  const pages = [...new Set(sentences.map((s) => s.page))].sort((a, b) => a - b);

  const columns = [
    {
      title: (
        <Checkbox
          checked={sentences.length > 0 && sentences.every((s) => s.relevant)}
          indeterminate={
            sentences.some((s) => s.relevant) && !sentences.every((s) => s.relevant)
          }
          onChange={(e) => toggleAll(e.target.checked)}
        >
          Relevant
        </Checkbox>
      ),
      dataIndex: 'relevant',
      width: 120,
      render: (_: boolean, record: SentenceRow) => (
        <Checkbox checked={record.relevant} onChange={() => toggleRow(record.key)} />
      ),
    },
    {
      title: 'Page',
      dataIndex: 'page',
      width: 80,
      sorter: (a: SentenceRow, b: SentenceRow) => a.page - b.page,
    },
    {
      title: 'Sentence',
      dataIndex: 'sentence',
      ellipsis: true,
    },
    {
      title: 'Label',
      dataIndex: 'relevant',
      width: 100,
      render: (relevant: boolean) => (
        <Tag color={relevant ? 'green' : 'red'}>
          {relevant ? 'Relevant' : 'Irrelevant'}
        </Tag>
      ),
    },
  ];

  return (
    <div>
      <Title level={4}>Upload PDF & Label Sentences</Title>
      <Text type="secondary">
        Upload a PDF to extract sentences, then mark pages/sentences as relevant or irrelevant.
      </Text>

      <Divider />

      <Card size="small" style={{ marginBottom: 16 }}>
        <Space direction="vertical" style={{ width: '100%' }}>
          <Upload
            accept=".pdf"
            showUploadList={false}
            beforeUpload={handleUpload}
            maxCount={1}
          >
            <Button icon={<UploadOutlined />} loading={loading}>
              Upload PDF
            </Button>
          </Upload>
          {pdfFilename && <Text>File: <strong>{pdfFilename}</strong></Text>}
        </Space>
      </Card>

      {sentences.length > 0 && (
        <>
          <Card size="small" style={{ marginBottom: 16 }}>
            <Space wrap>
              <Text strong>Page controls:</Text>
              {pages.map((page) => {
                const pageSentences = sentences.filter((s) => s.page === page);
                const allChecked = pageSentences.every((s) => s.relevant);
                const someChecked = pageSentences.some((s) => s.relevant);
                return (
                  <Checkbox
                    key={page}
                    checked={allChecked}
                    indeterminate={someChecked && !allChecked}
                    onChange={(e) => togglePage(page, e.target.checked)}
                  >
                    Page {page}
                  </Checkbox>
                );
              })}
            </Space>
          </Card>

          <Table
            dataSource={sentences}
            columns={columns}
            size="small"
            pagination={{ pageSize: 50, showSizeChanger: true }}
            scroll={{ y: 500 }}
          />

          <Divider />

          <Space>
            <Input
              placeholder="Dataset name"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              style={{ width: 300 }}
            />
            <Button
              type="primary"
              icon={<SaveOutlined />}
              onClick={handleSave}
              loading={saving}
            >
              Save Dataset
            </Button>
          </Space>
        </>
      )}
    </div>
  );
}
