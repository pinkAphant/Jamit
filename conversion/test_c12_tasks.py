import unittest
from c12_tasks import tasks, reconstruct, target_doc, compact


def measure(system, brief, answer):
    return len(answer)


class Fragments(unittest.TestCase):
    def check(self, doc, limit):
        rows = list(tasks(doc, 'Build C12', measure, limit))
        self.assertEqual(compact(reconstruct(rows)),compact(doc))
        self.assertTrue(all(r['tokens'] <= limit for r in rows))
        return rows

    def test_whole(self):
        self.assertEqual(self.check({'name':'test'},100)[0]['task'],'whole')

    def test_nested(self):
        doc = {'bodies':[{'id':'a','solids':list(range(120)),'joint':{'parent':'p'}}]}
        self.check(doc,28)

    def test_mapping(self):
        doc = {'parts':{str(i):{'size':[i]*3} for i in range(100)}}
        rows = self.check(doc,120)
        with self.assertRaises(ValueError):
            reconstruct(rows[1:])

    def test_malicious_source(self):
        with self.assertRaises(ValueError):
            target_doc("doc = open('should-never-be-created', 'w')")

    def test_oversized_scalar(self):
        with self.assertRaises(ValueError):
            list(tasks({'name':'x'*1000},'Build',measure,100))


if __name__=='__main__':
    unittest.main()
